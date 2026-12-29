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
        self.git("init", "-q")
        self.git("add", ".")
        self.baseline = self.git("write-tree").strip()

    def git(self, *args):
        return subprocess.check_output(["git", *args], cwd=self.root, text=True)

    def gate(self, error=None):
        self.git("add", "-A")
        result = subprocess.run(
            [sys.executable, "-P", str(GATE), self.baseline], check=False, cwd=self.root,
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


if __name__ == "__main__":
    unittest.main()
