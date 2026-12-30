import json
import subprocess
import sys
import tempfile
import unittest
from decimal import Decimal
from pathlib import Path

import parity_gate

HERE = Path(__file__).resolve().parent
FIXTURE = HERE / "fixtures/m5-max-parity.json"


def run_gate(path):
    return subprocess.run(
        [sys.executable, parity_gate.__file__, path],
        capture_output=True,
        text=True,
        check=False,
    )


class ParityGateTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name) / "parity.json"
        self.scores = {k: float(v) for k, v in parity_gate.M4_TARGETS.items()}

    def check_scores(self, scores):
        self.path.write_text(json.dumps({"chip": "M5 Max", "categories": scores}))
        return run_gate(self.path)

    def test_fixture_and_exact_targets_pass(self):
        for result in (run_gate(FIXTURE), self.check_scores(self.scores)):
            self.assertEqual(result.returncode, 0, result.stderr + result.stdout)
            self.assertEqual(result.stdout.count("PASS "), 8)

    def test_each_category_can_fail_alone(self):
        for name, floor in parity_gate.M4_TARGETS.items():
            with self.subTest(category=name):
                score = floor - Decimal("0.1")
                result = self.check_scores({**self.scores, name: float(score)})
                self.assertEqual(result.returncode, 1, result.stderr + result.stdout)
                self.assertEqual(result.stdout.count("FAIL "), 1)
                self.assertIn(
                    f"FAIL {name}: M5 Max={score}%, M4 target={floor}% (delta -0.1 pp)",
                    result.stdout,
                )

    def test_report_all_misses_without_rounding_or_averaging(self):
        result = self.check_scores(
            {**self.scores, "CPU": 999, "Web": 95.39999, "Energy": 0}
        )
        self.assertEqual(result.returncode, 1)
        self.assertIn("PASS CPU", result.stdout)
        self.assertIn("FAIL Energy: M5 Max=0%, M4 target=143.6%", result.stdout)
        self.assertIn("FAIL Web: M5 Max=95.39999%, M4 target=95.4%", result.stdout)

    def test_wrong_category_names_fail_even_with_eight_scores(self):
        self.scores["Other"] = self.scores.pop("RAM")
        result = self.check_scores(self.scores)
        self.assertEqual(result.returncode, 2)
        self.assertIn("missing ['RAM'], unexpected ['Other']", result.stderr)

    def test_invalid_scores_are_not_silently_accepted(self):
        for bad in (True, "100", None, float("nan"), float("inf")):
            with self.subTest(score=bad):
                result = self.check_scores({**self.scores, "CPU": bad})
                self.assertEqual(result.returncode, 2)
                self.assertIn("CPU", result.stderr)

    def test_bad_receipts_fail_with_a_diagnostic(self):
        for text, reason in (
            ("{", "Expecting"),
            ('{"chip":"M4"}', "M5 Max"),
            ('{"chip":"M5 Max"}', "categories"),
            (
                '{"chip":"M5 Max","categories":{"Web":1,"Web":100}}',
                "duplicate key 'Web'",
            ),
        ):
            with self.subTest(text=text):
                self.path.write_text(text)
                result = run_gate(self.path)
                self.assertEqual(result.returncode, 2)
                self.assertIn(reason, result.stderr)
                self.assertNotIn("Traceback", result.stderr)
