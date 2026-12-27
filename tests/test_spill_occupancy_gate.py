# Copyright © 2026 Joshua Warren / mlx-omarchy contributors.
# SPDX-License-Identifier: MIT
"""Offline coverage for the metal-xray spill/occupancy spec suite
(scripts/ci/spill_occupancy_gate.py): Coreglass v1 bundle rules and
per-shader limits on the two raw captures behind the committed bundle."""

import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts" / "ci"))
import shaderstats  # noqa: E402
import spill_occupancy_gate as gate  # noqa: E402

GATE = ROOT / "scripts" / "ci" / "spill_occupancy_gate.py"
COMMITTED = (ROOT / "receipts" / "2026-12-25-g14-spill-occupancy-ci"
             / "coreglass-v1-bundle.json")

SPILL = {"id": "xray.0.spill.free.shader.share", "component": "gpu",
         "label": "spill-free shader share", "value": 90.9090909090909,
         "ceiling": 100.0, "unit": "%", "prov": "modeled",
         "src": "receipts/lane/shaderdb.log"}
OCCUPANCY = {"id": "xray.3.occupancy.at.64.regs",
             "label": "occupancy at 64 regs (steel_matmul)",
             "value": 37.5, "ceiling": 50.0, "unit": "%",
             "prov": "modeled", "component": "gpu",
             "src": "receipts/lane/metal-xray.json"}


def bundle(*metrics, **over):
    """A minimal well-formed coreglass/v1 bundle; **over patches the top level."""
    doc = {"schema": gate.BUNDLE_SCHEMA, "title": "x-ray receipts",
           "host": {}, "metrics": [dict(m) for m in metrics],
           "sources": [m["src"] for m in metrics],
           "not_captured": ["per-kernel attribution detail"]}
    doc.update(over)
    return doc


def errs(doc):
    return gate.violations(doc)


class BundleContractTests(unittest.TestCase):
    def test_a_well_formed_bundle_passes(self):
        self.assertEqual(errs(bundle(SPILL, OCCUPANCY)), [])

    def test_a_foreign_schema_is_named(self):
        out = errs(bundle(SPILL, schema="coreglass/xray-report/v2"))
        self.assertTrue(any("bundle-contract" in e and "schema" in e for e in out), out)

    def test_an_empty_bundle_cannot_pass_silently(self):
        self.assertTrue(any("metrics is missing or empty" in e
                            for e in errs(bundle())))
        self.assertTrue(any("metrics is missing or empty" in e
                            for e in errs(bundle(SPILL, metrics=[]))))

    def test_a_non_object_bundle_is_rejected(self):
        self.assertTrue(any("not a JSON object" in e for e in errs([1, 2])))

    def test_a_metric_needs_id_unit_src_and_finite_numbers(self):
        for patch in ({"id": ""}, {"id": None}, {"unit": ""}, {"src": None},
                      {"value": None}, {"value": float("nan")},
                      {"value": float("inf")}, {"ceiling": None},
                      {"ceiling": "100"}):
            out = errs(bundle(dict(SPILL, **patch)))
            self.assertTrue(any("bundle-contract" in e for e in out), (patch, out))

    def test_duplicate_metric_ids_are_named(self):
        twin = dict(SPILL, label="spill-free shader share (again)")
        out = errs(bundle(SPILL, twin))
        self.assertTrue(any("duplicate metric id" in e for e in out), out)

    def test_a_non_object_metric_is_rejected(self):
        out = errs(bundle(SPILL, metrics=[dict(SPILL), 7]))
        self.assertTrue(any("metrics[1] is not an object" in e for e in out), out)


class CeilingRuleTests(unittest.TestCase):
    def test_a_ceiling_violation_names_metric_value_ceiling_and_src(self):
        out = errs(bundle(SPILL, dict(SPILL, id="xray.9.spill", value=150.0,
                                      src="receipts/lane/spilled.log")))
        hit = [e for e in out if e.startswith("ceiling:")]
        self.assertEqual(len(hit), 1, out)
        self.assertIn("xray.9.spill", hit[0])
        self.assertIn("150", hit[0])
        self.assertIn("100", hit[0])
        self.assertIn("receipts/lane/spilled.log", hit[0])

    def test_an_occupancy_metric_is_held_to_its_ceiling(self):
        self.assertEqual(errs(bundle(SPILL, OCCUPANCY)), [])
        out = errs(bundle(SPILL, dict(OCCUPANCY, value=60.0)))
        self.assertTrue(any("ceiling:" in e and "occupancy" in e for e in out), out)

    def test_value_at_the_ceiling_passes(self):
        at = dict(SPILL, value=100.0)
        self.assertEqual(errs(bundle(at)), [])

    def test_float_noise_within_tolerance_passes(self):
        near = dict(SPILL, value=100.0 * (1 + gate.REL_TOL * 0.9))
        self.assertEqual(errs(bundle(near)), [])

    def test_a_ceiling_below_by_more_than_tolerance_fails(self):
        out = errs(bundle(dict(SPILL, value=100.001)))
        self.assertTrue(any("ceiling:" in e for e in out), out)


class SpillCoverageTests(unittest.TestCase):
    def test_a_bundle_without_spill_metrics_fails(self):
        only_occupancy = dict(OCCUPANCY, id="xray.4.alu.instruction.share",
                              label="ALU instruction share")
        out = errs(bundle(only_occupancy))
        self.assertTrue(any("spill-coverage" in e for e in out), out)

    def test_spill_in_the_label_counts_even_with_a_plain_id(self):
        self.assertEqual(errs(bundle(dict(SPILL, id="xray.0.share"))), [])


class CommittedBundleTests(unittest.TestCase):
    """The receipt this suite was wired around: never rots past the rules."""

    def test_the_committed_bundle_passes_the_suite(self):
        self.assertEqual(errs(json.loads(COMMITTED.read_text())), [])

    def test_the_committed_bundle_carries_a_spill_metric(self):
        doc = json.loads(COMMITTED.read_text())
        self.assertEqual(doc["schema"], gate.BUNDLE_SCHEMA)
        self.assertTrue(any("spill" in f"{m.get('id')} {m.get('label')}".lower()
                            for m in doc["metrics"]), doc["metrics"])


class ShaderCeilingTests(unittest.TestCase):
    """A ceiling on spill-free share cannot catch more spills or lower occupancy."""

    def capture(self, path, driver, count):
        records = shaderstats.parse_file(ROOT / "receipts" / path)
        self.assertEqual([r["driver"] for r in records], [driver] * count, path)
        shaderstats.summary(records)  # Reject missing or malformed counters.
        return records

    def test_m1_gdn_scan(self):
        # Compiler order: GPR pressure limits the number of resident threads.
        limits = [(201, 512), (183, 576), (55, 1024)]
        records = self.capture("2026-12-21-m1-gdn-scan/shaderdb.log", "agx", len(limits))
        for i, (record, (max_gprs, min_threads)) in enumerate(zip(records, limits), 1):
            with self.subTest(shader=i):
                self.assertEqual(record["spills_fills"], "0:0")
                self.assertEqual(record["scratch"], 0)
                self.assertLessEqual(record["gprs"], max_gprs)
                self.assertGreaterEqual(record["threads"], min_threads)

    def test_b60_prefill(self):
        records = self.capture("2026-12-17-b60-prefill-xray/cs_shader_stats.txt", "intel", 23)
        for i, record in enumerate(records, 1):
            with self.subTest(shader=i):
                # Only shaders 8 and 12 have uniform spills in the pinned capture.
                max_ops = 9 if i in (8, 12) else 0
                spills, fills = map(int, record["spills_fills"].split(":"))
                self.assertLessEqual(max(spills, fills), max_ops)
                self.assertLessEqual(record["scratch_memory_size"], 2048 if max_ops else 0)
                self.assertLessEqual(record["grf_registers"], 128)


class CompareTests(unittest.TestCase):
    def test_identical_bundles_match(self):
        self.assertEqual(gate.compare_documents(bundle(SPILL), bundle(SPILL)), [])

    def test_lost_added_and_changed_metrics_are_named(self):
        a = bundle(SPILL, OCCUPANCY)
        b = bundle(SPILL, dict(OCCUPANCY, value=40.0),
                   dict(OCCUPANCY, id="xray.5.occupancy.at.96.regs",
                        label="occupancy at 96 regs (qmm_backward)",
                        value=12.5))
        out = gate.compare_documents(a, b)
        self.assertTrue(any("added metric" in e for e in out), out)
        self.assertTrue(any("changed metric" in e
                            and "occupancy.at.64.regs" in e for e in out), out)
        out = gate.compare_documents(b, a)
        self.assertTrue(any("lost metric" in e
                            and "occupancy.at.96.regs" in e for e in out), out)

    def test_non_metric_top_level_changes_are_named(self):
        out = gate.compare_documents(bundle(SPILL),
                                     bundle(SPILL, title="other"))
        self.assertTrue(any("changed title" in e for e in out), out)


class CliTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.dir = Path(self.temp.name)

    def run_cli(self, *argv):
        return subprocess.run(
            [sys.executable, str(GATE), *argv], capture_output=True,
            check=False, text=True,
            env={**os.environ, "PYTHONPATH": str(ROOT / "scripts" / "ci")})

    def write(self, doc, name="b.json"):
        path = self.dir / name
        path.write_text(json.dumps(doc))
        return path

    def test_check_passes_and_fails_with_the_right_exit_codes(self):
        good = self.write(bundle(SPILL))
        self.assertEqual(self.run_cli("check", str(good)).returncode, 0)
        bad = self.write(bundle(dict(SPILL, value=101.0)), "bad.json")
        done = self.run_cli("check", str(bad))
        self.assertEqual(done.returncode, 1)
        self.assertIn("ceiling:", done.stdout)

    def test_check_reports_unreadable_and_invalid_bundles_as_failures(self):
        done = self.run_cli("check", str(self.dir / "missing.json"))
        self.assertEqual(done.returncode, 1)
        (self.dir / "broken.json").write_text("{not json")
        done = self.run_cli("check", str(self.dir / "broken.json"))
        self.assertEqual(done.returncode, 1)
        self.assertIn("invalid JSON", done.stdout)

    def test_compare_matches_and_differs(self):
        committed = self.write(bundle(SPILL), "committed.json")
        fresh = self.write(bundle(SPILL), "fresh.json")
        self.assertEqual(
            self.run_cli("compare", str(committed), str(fresh)).returncode, 0)
        moved = self.write(bundle(dict(SPILL, ceiling=90.0)), "moved.json")
        done = self.run_cli("compare", str(committed), str(moved))
        self.assertEqual(done.returncode, 1)
        self.assertIn("changed metric", done.stdout)

    def test_usage_error_exits_two(self):
        self.assertEqual(self.run_cli().returncode, 2)
        self.assertEqual(self.run_cli("wat", str(COMMITTED)).returncode, 2)


if __name__ == "__main__":
    unittest.main()
