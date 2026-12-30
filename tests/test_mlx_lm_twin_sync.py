#!/usr/bin/env python3
# Copyright © 2026 Joshua Warren / mlx-omarchy contributors.
# SPDX-License-Identifier: MIT
"""CI gate for mlx-lm twin-patch parity (#2613).

`patches/` (mlx-lm 0.31.3 series) and `patches/mlx-lm-0.32/` (0.32 series)
carry same-basename twin patches that used to be edited by hand, twice,
with no guard against one copy shipping stale. scripts/ci/mlx_lm_twin_sync.py
classifies every twin pair (identical / offsets-only / payload-same /
diverged) and requires each payload-diverged pair to be declared, with a
reason and pinned payload hashes, in patches/mlx-lm-twin-sync.json.
"""

import importlib.util
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SYNC = ROOT / "scripts" / "ci" / "mlx_lm_twin_sync.py"
MANIFEST = ROOT / "patches" / "mlx-lm-twin-sync.json"
APPLY = ROOT / "scripts" / "apply-mlx-lm-patches.sh"

spec = importlib.util.spec_from_file_location("mlx_lm_twin_sync", SYNC)
sync = importlib.util.module_from_spec(spec)
spec.loader.exec_module(sync)

PATCH_BASE = """--- a/mlx_lm/x.py
+++ b/mlx_lm/x.py
@@ -10,3 +10,4 @@
 keep
-old line
+new line
 tail
"""


class TwinPairClassTests(unittest.TestCase):
    def _pair(self, a_text, b_text):
        td = Path(self._td.name)
        a = td / "a.patch"
        b = td / "b.patch"
        a.write_text(a_text)
        b.write_text(b_text)
        return a, b

    def setUp(self):
        self._td = tempfile.TemporaryDirectory()
        self.addCleanup(self._td.cleanup)

    def test_identical(self):
        a, b = self._pair(PATCH_BASE, PATCH_BASE)
        self.assertEqual(sync.pair_class(a, b), "identical")

    def test_offsets_only(self):
        moved = PATCH_BASE.replace("@@ -10,3 +10,4 @@", "@@ -88,3 +88,4 @@")
        moved = "index 111..222 100644\n" + moved.replace(
            "--- a/mlx_lm/x.py", "index 333..444 100644\n--- a/mlx_lm/x.py"
        )
        a, b = self._pair(PATCH_BASE, moved)
        self.assertEqual(sync.pair_class(a, b), "offsets-only")

    def test_payload_same_through_context_drift(self):
        # Same +/- payload reindented for a differently-nested target file,
        # with different context lines and offsets: in sync.
        ported = PATCH_BASE.replace(
            "@@ -10,3 +10,4 @@\n keep\n-old line\n+new line\n tail\n",
            "@@ -40,4 +40,5 @@\n    keep\n-    old line\n+    new line\n    tail\n    tail2\n",
        )
        a, b = self._pair(PATCH_BASE, ported)
        self.assertEqual(sync.pair_class(a, b), "payload-same")

    def test_diverged_payload(self):
        other = PATCH_BASE.replace("+new line", "+newer line")
        a, b = self._pair(PATCH_BASE, other)
        self.assertEqual(sync.pair_class(a, b), "diverged")

    def test_diverged_when_one_side_drops_a_hunk(self):
        dropped = PATCH_BASE.replace("-old line\n", "")
        a, b = self._pair(PATCH_BASE, dropped)
        self.assertEqual(sync.pair_class(a, b), "diverged")


class TwinCheckFixtureTests(unittest.TestCase):
    """check/update against a synthetic series tree."""

    def setUp(self):
        self._td = tempfile.TemporaryDirectory()
        self.addCleanup(self._td.cleanup)
        td = Path(self._td.name)
        self.s031 = td / "patches"
        self.s032 = td / "patches" / "mlx-lm-0.32"
        self.manifest = td / "patches" / "mlx-lm-twin-sync.json"
        self.s032.mkdir(parents=True)
        self._saved = (sync.SERIES_031, sync.SERIES_032, sync.MANIFEST)
        sync.SERIES_031 = self.s031
        sync.SERIES_032 = self.s032
        sync.MANIFEST = self.manifest
        self.addCleanup(self._restore)

    def _restore(self):
        sync.SERIES_031, sync.SERIES_032, sync.MANIFEST = self._saved

    def _write_pair(self, name, a_text, b_text):
        (self.s031 / name).write_text(a_text)
        (self.s032 / name).write_text(b_text)

    def test_undeclared_divergence_fails(self):
        self._write_pair("p.patch", PATCH_BASE, PATCH_BASE.replace("+new line", "+newer"))
        self.manifest.write_text(json.dumps({"version": 1, "diverged": {}}))
        self.assertEqual(sync.cmd_check(), 1)

    def test_declared_divergence_passes_and_update_roundtrips(self):
        self._write_pair("p.patch", PATCH_BASE, PATCH_BASE.replace("+new line", "+newer"))
        self.assertEqual(sync.cmd_update(), 0)
        self.assertEqual(sync.cmd_check(), 1)  # TODO reason must fail
        data = json.loads(self.manifest.read_text())
        data["diverged"]["p.patch"]["reason"] = "a forced port"
        self.manifest.write_text(json.dumps(data))
        self.assertEqual(sync.cmd_check(), 0)

    def test_declared_pair_drifting_further_fails(self):
        self._write_pair("p.patch", PATCH_BASE, PATCH_BASE.replace("+new line", "+newer"))
        sync.cmd_update()
        data = json.loads(self.manifest.read_text())
        data["diverged"]["p.patch"]["reason"] = "a forced port"
        self.manifest.write_text(json.dumps(data))
        (self.s032 / "p.patch").write_text(
            PATCH_BASE.replace("+new line", "+newest line")
        )
        self.assertEqual(sync.cmd_check(), 1)

    def test_stale_entry_for_resynced_pair_fails(self):
        self._write_pair("p.patch", PATCH_BASE, PATCH_BASE)
        self.manifest.write_text(json.dumps(
            {"version": 1, "diverged": {"p.patch": {"sha031": "x", "sha032": "y", "reason": "gone"}}}))
        self.assertEqual(sync.cmd_check(), 1)

    def test_single_series_patches_are_ignored(self):
        (self.s031 / "only031.patch").write_text(PATCH_BASE)
        (self.s032 / "only032.patch").write_text(PATCH_BASE)
        self.manifest.write_text(json.dumps({"version": 1, "diverged": {}}))
        self.assertEqual(sync.cmd_check(), 0)


class RealTreeSyncTests(unittest.TestCase):
    def test_check_passes_on_the_checkout(self):
        r = subprocess.run(
            [sys.executable, str(SYNC), "check"], capture_output=True, text=True, timeout=60
        )
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        self.assertIn("twin sync:", r.stdout)

    def test_every_declared_pair_is_a_real_twin_pair(self):
        declared = json.loads(MANIFEST.read_text())["diverged"]
        for name in declared:
            with self.subTest(pair=name):
                self.assertTrue((ROOT / "patches" / name).is_file())
                self.assertTrue((ROOT / "patches" / "mlx-lm-0.32" / name).is_file())

    def test_ops_fallback_patch_wiring(self):
        # #2613 audit fix: the 0.31.3 series restores upstream's non-Metal
        # composed fallback behind the GDN fast route, as its own patch so
        # already-patched venvs pick it up.
        script = APPLY.read_text(encoding="utf-8")
        self.assertIn("mlx-lm-gated-delta-ops-fallback.patch", script)
        self.assertIn(
            'if [[ "$SERIES" == "patches" ]]; then\n  apply mlx-lm-gated-delta-ops-fallback.patch',
            script,
        )
        patch = (ROOT / "patches" / "mlx-lm-gated-delta-ops-fallback.patch").read_text()
        self.assertIn("if not mx.metal.is_available():", patch)
        self.assertIn("return gated_delta_ops(q, k, v, g, beta, state, mask)", patch)
        # 0.32 already carries the guard inside its fast-route twin; the
        # fallback patch is 0.31.3-only.
        self.assertFalse(
            (ROOT / "patches" / "mlx-lm-0.32" / "mlx-lm-gated-delta-ops-fallback.patch").exists()
        )


if __name__ == "__main__":
    unittest.main()
