"""Offline controls for the dispatch evidence consumed by both parity gates."""

import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts/ci"))
import fused_parity_gate as fused
import quant_dispatch_parity as quant


KERNELS = ["QmmVecBase", "QmmVecFused", "MatmulFallback"]
PASSED = "test cases: 1 | 1 passed | 0 failed\nassertions: 2 | 2 passed | 0 failed\n"


def meta(written):
    return {"k": "meta", "capacity": 4096, "written": written, "dropped": 0, "busy_dropped": 0}


def dispatch(seq, kernel):
    return {"k": "e", "seq": seq, "kind": "cmd_record", "sub": "dispatch", "d": kernel}


SUMMARY = {"k": "summary", "totals": []}


class TimelineCompletenessTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name) / "step-timeline.ndjson"

    def write(self, *records):
        self.path.write_text("".join(json.dumps(record) + "\n" for record in records))
        return fused.timeline_kernels(self.path, KERNELS)

    def test_complete_trace_reports_dispatches_not_lookups(self):
        lookup = {"k": "e", "seq": 1, "kind": "pipeline_lookup", "sub": "pipeline_hit", "d": 2}
        seen = self.write(meta(3), dispatch(0, 0), lookup, dispatch(2, 1), SUMMARY)
        self.assertEqual(seen, {"QmmVecBase", "QmmVecFused"})
        self.assertEqual(self.write(meta(0), SUMMARY), set())

    def test_missing_trace_cannot_pass_a_conditional_only_fused_gate(self):
        table = {"gates": {"r": {"binary": "b", "case": "r", "kernels_admission": {"QmmVecFused": "QmmVecBase"}}}}
        with patch.object(fused, "provenance", return_value=([], [])), patch.object(
                fused, "run_case", return_value=(PASSED, 0, self.path)):
            errors = fused.run(table, KERNELS, self.path.parent, budget=0)
        self.assertTrue(any("kernel coverage is unproven" in error for error in errors), errors)

    def test_truncated_trace_cannot_hide_a_forbidden_quant_dispatch(self):
        row = {"id": "r", "vulkan": {"require": ["^Qmm"], "forbid": ["^Matmul"]}}
        full = self.write(meta(2), dispatch(0, 0), dispatch(1, 2), SUMMARY)
        self.assertTrue(any("forbidden" in e for e in quant.judge(row, PASSED, 0, full)))
        prefix = self.write(meta(2), dispatch(0, 0))  # writer stopped just before the fallback
        self.assertTrue(any("dispatch is unproven" in e for e in quant.judge(row, PASSED, 0, prefix)))

    def test_incomplete_or_inconsistent_records_are_unproven(self):
        fixtures = {
            "missing_footer": (meta(1), dispatch(0, 0)),
            "short_event_count": (meta(2), dispatch(0, 0), SUMMARY),
            "extra_event": (meta(0), dispatch(0, 0), SUMMARY),
            "gap": (meta(1), dispatch(1, 0), SUMMARY),
            "repeated_sequence": (meta(2), dispatch(0, 0), dispatch(0, 1), SUMMARY),
            "trailing_record": (meta(1), dispatch(0, 0), SUMMARY, dispatch(1, 1)),
            "dropped": ({**meta(1), "dropped": 1}, dispatch(0, 0), SUMMARY),
            "busy_dropped": ({**meta(1), "busy_dropped": 1}, dispatch(0, 0), SUMMARY),
            "bad_dispatch_id": (meta(1), dispatch(0, True), SUMMARY),
            "bad_meta": ({"k": "meta", "written": 0}, SUMMARY),
        }
        for name, records in fixtures.items():
            with self.subTest(name=name):
                self.assertIsNone(self.write(*records))

    def test_invalid_ndjson_is_unproven_instead_of_raising(self):
        self.path.write_text(json.dumps(meta(0)) + '\n{"k":"sum')
        self.assertIsNone(fused.timeline_kernels(self.path, KERNELS))
        self.path.write_bytes(b"")
        self.assertIsNone(fused.timeline_kernels(self.path, KERNELS))


if __name__ == "__main__":
    unittest.main()
