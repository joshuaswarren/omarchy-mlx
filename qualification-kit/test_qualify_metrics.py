"""Receipt-metric admission in qualify.py: a whole number past the float
range is unusable timing/metric data, not a crash of the aggregation.

Run: python -m pytest -q qualification-kit/test_qualify_metrics.py
"""
import importlib.util
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent


def load_qualify():
    spec = importlib.util.spec_from_file_location(
        "qualify", HERE / "qualify.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


HUGE = 10 ** 400


def _valid_benchmark():
    return {
        "generated": 64,
        "device": "Apple M4",
        "ids_sha256_16": "0123456789abcdef",
        "prompt_tokens": 128,
        "decode_tps": 41.0,
        "prefill_tps": 300.0,
        "prefill_s": 0.4,
    }


class QualifyReceiptMetrics(unittest.TestCase):
    def setUp(self):
        self.q = load_qualify()

    def test_benchmark_result_accepts_a_valid_receipt(self):
        row = self.q.benchmark_result(_valid_benchmark())
        self.assertIsNotNone(row)
        self.assertEqual(row["decode_tps"], 41.0)

    def test_benchmark_result_rejects_a_whole_number_past_the_float_range(self):
        for key in ("decode_tps", "prefill_tps", "prefill_s"):
            receipt = _valid_benchmark() | {key: HUGE}
            self.assertIsNone(
                self.q.benchmark_result(receipt),
                f"huge int in {key} must skip the row, not overflow")

    def test_benchmark_result_rejects_bool_and_inf_metrics(self):
        self.assertIsNone(self.q.benchmark_result(_valid_benchmark() | {"decode_tps": True}))
        self.assertIsNone(self.q.benchmark_result(_valid_benchmark() | {"decode_tps": float("inf")}))

    def test_ane_summary_drops_a_whole_number_past_the_float_range(self):
        result = {"available": True, "ane": "match", "errors": 0, "calls": 20,
                  "golden_sha256": "g" * 64, "sha256": "g" * 64,
                  "min_ms": HUGE, "median_ms": 3.0}
        summary = self.q.ane_result(0, result, mac=True)
        self.assertNotIn("min_ms", summary)
        self.assertEqual(summary["median_ms"], 3.0)

    def test_finite_nonneg_table(self):
        self.assertIsNone(self.q._finite_nonneg(HUGE))
        self.assertIsNone(self.q._finite_nonneg(True))
        self.assertIsNone(self.q._finite_nonneg(float("nan")))
        self.assertIsNone(self.q._finite_nonneg(-1.0))
        self.assertEqual(self.q._finite_nonneg(0), 0.0)
        self.assertEqual(self.q._finite_nonneg(2.5), 2.5)


if __name__ == "__main__":
    unittest.main()
