"""analyze_w1.classes(): optional fields and non-finite durations.

The sibling parser (analyze_decode_profile) reads driver records with
.get() defaults; analyze_w1 indexed r["bar"] and len(r["b"]) directly,
so a record written without the optional barrier flag (barriers are an
instrumentation mode, not a constant) or without bindings crashed the
whole census with KeyError after the stream header had already printed.
A NaN t1 (a JSON NaN literal) passed load() and silently poisoned the
class total, the median list, and every bar%/slope print downstream.
"""

import importlib.util
import unittest
from pathlib import Path

TOOL = Path(__file__).resolve().parent.parent / "tools/dfuse/analyze_w1.py"
_spec = importlib.util.spec_from_file_location("analyze_w1_under_test", TOOL)
w1 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(w1)


def rec(**over):
    base = {"p": 1, "e": 5, "gx": 1, "gy": 1, "gz": 1,
            "b": [[1]], "t0": 10, "t1": 30, "bar": 0}
    base.update(over)
    return base


class W1ClassesOptionalFields(unittest.TestCase):
    def test_a_record_without_the_optional_bar_flag_is_counted(self):
        cls, _ = w1.classes([rec() | {"bar": None}], 1)
        self.assertEqual(cls[(1, 5, 1, 1, 1, 1)][3], 0)

    def test_a_record_with_bar_true_counts_one_barrier(self):
        cls, _ = w1.classes([rec(bar=1)], 1)
        self.assertEqual(cls[(1, 5, 1, 1, 1, 1)][3], 1)

    def test_a_record_without_bindings_is_classed_by_zero_binds(self):
        cls, _ = w1.classes([rec(b=None)], 1)
        self.assertIn((1, 5, 1, 1, 1, 0), cls)
        self.assertNotIn((1, 5, 1, 1, 1, 1), cls)

    def test_a_nan_t1_is_skipped_not_folded_into_the_class(self):
        good = rec(t0=20, t1=40)
        cls, _ = w1.classes([rec(t1=float("nan")), rec(t1=float("inf")), good], 1)
        self.assertEqual(cls[(1, 5, 1, 1, 1, 1)][0], 1)
        self.assertEqual(cls[(1, 5, 1, 1, 1, 1)][1], 0.02)

    def test_a_negative_duration_is_skipped(self):
        cls, _ = w1.classes([rec(t0=30, t1=10), rec(t0=20, t1=40)], 1)
        self.assertEqual(cls[(1, 5, 1, 1, 1, 1)][0], 1)
        self.assertEqual(cls[(1, 5, 1, 1, 1, 1)][1], 0.02)

    def test_good_rows_still_aggregate(self):
        cls, order = w1.classes([rec(t0=20, t1=40, bar=1), rec(t0=20, t1=40)], 1)
        self.assertEqual(cls[(1, 5, 1, 1, 1, 1)], [2, 0.04, [0.02, 0.02], 1])
        self.assertEqual(len(order), 2)


if __name__ == "__main__":
    unittest.main()
