"""Exercise the gate with the same pinned Coreglass checkout as CI."""
import hashlib
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
COREGLASS = ROOT / ".work/coreglass"
GATE = ROOT / "scripts/ci/coreglass_evidence.py"


@unittest.skipUnless(COREGLASS.is_dir(), "requires the Coreglass gate checkout")
class CoreglassEvidenceTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.kernel = self.root / "example.comp"
        self.kernel.write_text("// original\n")
        self.ane = self.root / "overlay/mlx/backend/omarchy/ane/worker.cpp"
        self.ane.parent.mkdir(parents=True)
        self.ane.write_text("// original\n")
        self.bundle = self.root / "overlay/tests/omarchy/ane/ane-safety.spec-evidence.json"
        self.bundle.parent.mkdir(parents=True)
        self.git("init", "-q")
        self.git("add", ".")
        self.baseline = self.git("write-tree").strip()

    def git(self, *args):
        return subprocess.check_output(["git", *args], cwd=self.root, text=True)

    def gate(self, error=None):
        self.git("add", "-A")
        result = subprocess.run(
            [sys.executable, "-P", str(GATE), self.baseline, self.baseline], check=False, cwd=self.root,
            env={**os.environ, "PYTHONPATH": str(COREGLASS)}, capture_output=True, text=True)
        if error is None:
            self.assertEqual(result.returncode, 0, result.stderr)
        else:
            self.assertNotEqual(result.returncode, 0)
            self.assertIn(error, result.stderr)

    def test_only_unchanged_kernels_can_omit_evidence(self):
        self.gate()
        (self.root / "new.comp").write_text("// new\n")
        self.gate("provide new.comp.spec-evidence.json")
        (self.root / "new.comp").unlink()
        self.kernel.write_text("// changed\n")
        self.gate("provide example.comp.spec-evidence.json")

    def test_sidecar_is_bound_to_source_and_cannot_be_removed(self):
        self.kernel.write_text("// changed\n")
        sidecar = self.root / "example.comp.spec-evidence.json"
        fixture = json.loads((COREGLASS / "specs/evidence/ci.json").read_text())
        fixture.update(prov="measured", source_sha256=hashlib.sha256(self.kernel.read_bytes()).hexdigest())
        sidecar.write_text(json.dumps(fixture))
        self.gate()
        self.kernel.write_text("// stale\n")
        self.gate("source_sha256")
        sidecar.unlink()
        self.gate("provide example.comp.spec-evidence.json")

    def test_violating_evidence_in_an_ordinary_receipt_fails(self):
        fixture = json.loads((COREGLASS / "specs/evidence/ci.json").read_text())
        case = next(row for row in fixture["observations"] if row["invariant"] == "NUM-BIT-DETERMINISM")
        case["candidate"][0] = 2.0
        (self.root / "receipt.json").write_text(json.dumps(fixture))
        self.gate("NUM-BIT-DETERMINISM")

    def test_spill_over_the_pack_limit_fails(self):
        fixture = json.loads((COREGLASS / "specs/evidence/ci.json").read_text())
        fixture["observations"] = [{
            "invariant": "GPU-SPILL-NVIDIA",
            "values": {"spill_stores_bytes": 1, "spill_loads_bytes": 0},
        }]
        (self.root / "receipt.json").write_text(json.dumps(fixture))
        self.gate("GPU-SPILL-NVIDIA")

    def write_bundle(self, **changes):
        fixture = json.loads((COREGLASS / "specs/evidence/ci.json").read_text())
        self.git("add", "-A")
        digest = subprocess.check_output(
            [sys.executable, "-P", str(GATE), "--ane-digest"], cwd=self.root,
            env={**os.environ, "PYTHONPATH": str(COREGLASS)}, text=True).strip()
        fixture.update(prov="measured", source_sha256=digest)
        fixture.update(changes)
        self.bundle.write_text(json.dumps(fixture))

    def test_changed_ane_source_needs_a_bundle(self):
        self.gate()
        self.ane.write_text("// changed\n")
        self.gate("ANE safety spec bundle is missing")
        self.write_bundle()
        self.gate()
        self.bundle.unlink()
        self.gate("ANE safety spec bundle is missing")

    def test_every_ane_source_path_matches_tracked_files(self):
        listed = subprocess.check_output(
            [sys.executable, "-P", "-c",
             "import runpy, sys; print(*runpy.run_path(sys.argv[1])['ANE_SOURCES'], sep='\\n')", str(GATE)],
            env={**os.environ, "PYTHONPATH": str(COREGLASS)}, text=True).split()
        self.assertTrue(listed)
        for path in listed:
            with self.subTest(path=path):
                self.assertTrue(subprocess.check_output(["git", "ls-files", "--", path], cwd=ROOT))

    def test_runtime_pin_change_needs_a_bundle(self):
        pin = self.root / ("overlay/tools/mlx-omarchy-parakeet/share/mlx-omarchy/"
                           "parakeet-1/parakeet-runtime-pin.json")
        pin.parent.mkdir(parents=True)
        pin.write_text("{}\n")
        self.gate("ANE safety spec bundle is missing")

    def test_added_and_deleted_ane_sources_need_a_bundle(self):
        added = self.ane.with_name("new.h")
        added.write_text("// new\n")
        self.gate("ANE safety spec bundle is missing")
        added.unlink()
        self.gate()
        self.ane.unlink()
        self.gate("ANE safety spec bundle is missing")

    def test_bundle_goes_stale_when_an_ane_source_moves(self):
        self.ane.write_text("// changed\n")
        self.write_bundle()
        self.ane.write_text("// changed again\n")
        self.gate("ANE safety spec bundle is stale")
        self.write_bundle()
        self.gate()
        self.ane.rename(self.ane.with_name("renamed.cpp"))
        self.gate("ANE safety spec bundle is stale")

    def test_bundle_must_be_measured_complete_and_in_bounds(self):
        self.ane.write_text("// changed\n")
        self.write_bundle(prov="demo")
        self.gate("prov")
        observations = json.loads((COREGLASS / "specs/evidence/ci.json").read_text())["observations"]
        self.write_bundle(observations=[o for o in observations if o["invariant"] != "ANE-TM-HEADROOM"])
        self.gate("missing ANE-TM-HEADROOM")
        for row in observations:
            if row["invariant"] == "ANE-FORBIDDEN-ACCESS":
                row["paths"] = ["/dev/mem"]
        self.write_bundle(observations=observations)
        self.gate("/dev/mem was opened")


if __name__ == "__main__":
    unittest.main()
