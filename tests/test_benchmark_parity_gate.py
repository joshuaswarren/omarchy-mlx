"""Exercise the M4 / M5 Max CLI with synthetic, differently ordered receipts."""
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path


TESTS = Path(__file__).resolve().parent
GATE = TESTS.parent / "scripts/ci/benchmark_parity_gate.py"
FIXTURES = TESTS / "fixtures/benchmark_parity"
M4 = FIXTURES / "m4.json"
M5 = FIXTURES / "m5-max.json"
VIDEO = "HW Video Decode"


class BenchmarkParityTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.baseline = json.loads(M4.read_text())["categories"]
        self.target = json.loads(M5.read_text())["categories"]

    def write(self, data, filename="input.json"):
        path = self.root / filename
        path.write_text(json.dumps(data))
        return path

    def gate(self, expected, m4=M4, m5=M5, thresholds=None):
        args = [sys.executable, GATE, m4, m5]
        if thresholds is not None:
            args.extend(["--thresholds", self.write(thresholds, "floors.json")])
        result = subprocess.run(args, text=True, capture_output=True, timeout=10)
        self.assertEqual(result.returncode, expected, result.stdout + result.stderr)
        if expected == 2:
            self.assertEqual(result.stdout, "")
            self.assertNotIn("Traceback", result.stderr)
            return result.stderr
        self.assertEqual(result.stderr, "")
        self.assertEqual(len(result.stdout.splitlines()), 8)
        return result.stdout

    def test_matches_by_name_and_passes_on_exact_floors(self):
        output = self.gate(0)
        expected = {VIDEO: "278.8", "HW Video Encode": "300", "CPU Single Core": "100",
                    "CPU Multi Core": "200", "GPU Compute": "150", "Memory Bandwidth": "125",
                    "Disk Read": "110", "Disk Write": "125"}
        for category, percent in expected.items():
            self.assertIn(f"PASS {category}: {percent}% of M4", output)

    def test_video_just_below_the_floor_fails_without_rounding(self):
        path = self.root / "below.json"
        path.write_text(M5.read_text().replace("139.4", "139.39999999999999999999999999999"))
        output = self.gate(1, m5=path)
        self.assertIn(f"FAIL {VIDEO}: 278.799", output)
        self.assertEqual(output.count("PASS"), 7)

    def test_each_category_can_fail_the_gate_on_its_own(self):
        for name in self.target:
            with self.subTest(name=name):
                scores = {**self.target, name: self.baseline[name] * 99 / 100}
                output = self.gate(1, m5=self.write(scores))
                self.assertRegex(output, rf"FAIL {name}: 99(?:\.0+)?%")
                self.assertEqual(output.count("FAIL"), 1)

    def test_all_misses_are_reported_including_zero_throughput(self):
        self.target.update({VIDEO: 139, "GPU Compute": 0})
        output = self.gate(1, m5=self.write(self.target))
        self.assertIn(f"FAIL {VIDEO}: 278% of M4 (minimum 278.8%)", output)
        self.assertIn("FAIL GPU Compute: 0% of M4 (minimum 100%)", output)

    def test_thresholds_are_percentages_and_apply_only_to_named_categories(self):
        self.gate(0, thresholds={"GPU Compute": 150})
        output = self.gate(1, thresholds={"GPU Compute": 150.1})
        self.assertIn("FAIL GPU Compute: 150% of M4 (minimum 150.1%)", output)
        self.assertIn(f"PASS {VIDEO}: 278.8% of M4 (minimum 278.8%)", output)

    def test_invalid_thresholds_cannot_silently_disable_a_gate(self):
        for thresholds in ({"typo": 100}, {VIDEO: 200}, {VIDEO: True}, {VIDEO: float("nan")},
                           {"GPU Compute": 0}, {"GPU Compute": 99.9}, {"GPU Compute": "150"}):
            with self.subTest(thresholds=thresholds):
                self.gate(2, thresholds=thresholds)

    def test_flat_receipts_can_include_a_chip_label(self):
        m4 = self.write({"chip": "Apple M4", **self.baseline}, "base.json")
        m5 = self.write({"chip": "M5 Max", **self.target}, "target.json")
        self.gate(0, m4=m4, m5=m5)

    def test_full_threshold_map_pins_names_even_if_both_receipts_change(self):
        thresholds = dict.fromkeys(self.baseline, 100)
        thresholds[VIDEO] = 278.8
        self.baseline["Disk"] = self.baseline.pop("Disk Read")
        self.target["Disk"] = self.target.pop("Disk Read")
        m4 = self.write(self.baseline, "base.json")
        m5 = self.write(self.target, "target.json")
        self.assertIn("Disk Read", self.gate(2, m4=m4, m5=m5, thresholds=thresholds))

    def test_refuses_swapped_chip_labels(self):
        self.assertIn("expected M4", self.gate(2, m4=M5, m5=M4))
        self.assertIn("expected M5 Max", self.gate(2, m5=M4))

    def test_refuses_incomplete_extra_or_mismatched_categories(self):
        self.assertIn("exactly 8", self.gate(2, m4=self.write({**self.baseline, "extra": 1})))
        score = self.target.pop("Disk Read")
        self.assertIn("exactly 8", self.gate(2, m5=self.write(self.target)))
        self.target["Disk"] = score
        self.assertIn("missing ['Disk Read']", self.gate(2, m5=self.write(self.target)))
        self.target["Other"] = self.target.pop(VIDEO)
        self.assertIn(VIDEO, self.gate(2, m5=self.write(self.target)))

    def test_refuses_blank_or_multiline_category_names(self):
        score = self.baseline.pop("Disk Read")
        for name in ("", " ", "Disk Read ", "Disk\nRead"):
            with self.subTest(name=name):
                m4 = self.write({**self.baseline, name: score})
                self.assertIn("invalid category name", self.gate(2, m4=m4))

    def test_refuses_bad_scores_and_zero_denominator(self):
        for value in (0, -1, True, None, "50", float("inf"), float("nan")):
            with self.subTest(value=value):
                self.assertIn(VIDEO, self.gate(2, m4=self.write({**self.baseline, VIDEO: value})))
        self.assertIn(VIDEO, self.gate(2, m5=self.write({**self.target, VIDEO: -1})))

    def test_refuses_missing_malformed_or_duplicate_json(self):
        path = self.root / "bad.json"
        self.assertIn(str(path), self.gate(2, m5=path))
        path.write_text("{")
        self.assertIn(str(path), self.gate(2, m5=path))
        path.write_text(M5.read_text().replace('"Disk Read":', '"Disk Read": 0, "Disk Read":'))
        self.assertIn("duplicate key 'Disk Read'", self.gate(2, m5=path))


if __name__ == "__main__":
    unittest.main()
