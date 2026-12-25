"""analyze_w1.classes(): optional fields and damaged timing scalars.

The sibling parser (analyze_decode_profile) reads driver records with
.get() defaults; analyze_w1 indexed r["bar"] and len(r["b"]) directly,
so a record written without the optional barrier flag or without
bindings crashed the whole census with KeyError after the stream header
had already printed. A NaN t1 (a JSON NaN literal) silently poisoned the
class total, the median list, and every downstream bar%/slope print.

The census contract: a record with an unusable t0/t1 still counts and
keeps its slot in `order` (dropping it shifts every later dispatch out
of its token alignment and the block signatures shatter); only its time
is left out of the class's us/tok and median. Damaged scalars - NaN,
inf, negative, a digit string too long to float, non-numeric text - and
missing grid keys are all tolerated, never an exception.
"""

import contextlib
import importlib.util
import io
import json
import os
import sys
import tempfile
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
        cls, _, _ = w1.classes([rec() | {"bar": None}], 1)
        self.assertEqual(cls[(1, 5, 1, 1, 1, 1)][3], 0)

    def test_a_record_with_bar_true_counts_one_barrier(self):
        cls, _, _ = w1.classes([rec(bar=1)], 1)
        self.assertEqual(cls[(1, 5, 1, 1, 1, 1)][3], 1)

    def test_a_record_without_bindings_is_classed_by_zero_binds(self):
        cls, _, _ = w1.classes([rec(b=None)], 1)
        self.assertIn((1, 5, 1, 1, 1, 0), cls)
        self.assertNotIn((1, 5, 1, 1, 1, 1), cls)

    def test_a_nan_t1_keeps_count_and_order_but_loses_time(self):
        good = rec(t0=20, t1=40)
        cls, order, bad = w1.classes(
            [rec(t1=float("nan")), rec(t1=float("inf")), good], 1)
        c = cls[(1, 5, 1, 1, 1, 1)]
        self.assertEqual(c[0], 3)          # all three dispatches count
        self.assertEqual(c[1], 0.02)       # only the good time contributes
        self.assertEqual(c[2], [0.02])
        self.assertEqual(len(order), 3)    # token alignment preserved
        self.assertEqual(bad, 2)

    def test_a_negative_duration_keeps_count_and_order_but_loses_time(self):
        cls, order, bad = w1.classes(
            [rec(t0=30, t1=10), rec(t0=20, t1=40)], 1)
        c = cls[(1, 5, 1, 1, 1, 1)]
        self.assertEqual(c[0], 2)
        self.assertEqual(c[1], 0.02)
        self.assertEqual(c[2], [0.02])
        self.assertEqual(len(order), 2)
        self.assertEqual(bad, 1)

    def test_a_huge_t1_does_not_raise(self):
        cls, order, bad = w1.classes(
            [rec(t1=10**400), rec(t0=20, t1=40)], 1)
        self.assertEqual(cls[(1, 5, 1, 1, 1, 1)][0], 2)
        self.assertEqual(bad, 1)
        self.assertEqual(len(order), 2)

    def test_a_text_t1_does_not_raise(self):
        cls, order, bad = w1.classes(
            [rec(t1="garbage"), rec(t0=20, t1=40)], 1)
        self.assertEqual(cls[(1, 5, 1, 1, 1, 1)][0], 2)
        self.assertEqual(bad, 1)
        self.assertEqual(len(order), 2)

    def test_a_record_without_gx_does_not_raise(self):
        r = rec()
        del r["gx"]
        cls, order, bad = w1.classes([r, rec(t0=20, t1=40)], 1)
        self.assertIn((1, 5, None, 1, 1, 1), cls)
        self.assertEqual(len(order), 2)

    def test_good_rows_still_aggregate(self):
        cls, order, bad = w1.classes(
            [rec(t0=20, t1=40, bar=1), rec(t0=20, t1=40)], 1)
        self.assertEqual(cls[(1, 5, 1, 1, 1, 1)], [2, 0.04, [0.02, 0.02], 1])
        self.assertEqual(len(order), 2)
        self.assertEqual(bad, 0)


COMPUTE_H = """enum class ComputeKernel : uint32_t {
    elem_add,
    rmsnorm,
    sdpa,
};
"""


def _write_stream(dirpath, tag, records):
    path = os.path.join(dirpath, f"prof-{tag}.ndjson")
    with open(path, "w") as f:
        for r in records:
            f.write('{"k":"d","s":1' +
                    "".join(f',"{k}":{json.dumps(v)}' for k, v in r.items()) +
                    "}\n")
    return path


class W1MainTableLoop(unittest.TestCase):
    """The table loop in main() indexes names[key[1]]: a record with a
    missing or non-int `e`, or a scalar `b`, must not end the run."""

    def _run_main(self, tail_records):
        with tempfile.TemporaryDirectory() as d:
            _write_stream(d, "2b-d64", [rec()])
            filler = [rec() for _ in range(449 - len(tail_records))]
            _write_stream(d, "2b-d512", filler + tail_records)
            h = os.path.join(d, "compute.h")
            with open(h, "w") as f:
                f.write(COMPUTE_H)
            argv = sys.argv
            sys.argv = ["analyze_w1.py", d, h]
            try:
                buf = io.StringIO()
                with contextlib.redirect_stdout(buf):
                    w1.main()
            finally:
                sys.argv = argv
            return buf.getvalue()

    def test_main_table_loop_survives_a_record_without_e(self):
        bad = rec()
        del bad["e"]
        out = self._run_main([bad] + [rec()] * 11)
        self.assertIn("class table", out)
        self.assertIn("enumNone", out)

    def test_main_table_loop_survives_text_and_negative_e(self):
        out = self._run_main([rec(e="x"), rec(e=-1)] + [rec()] * 10)
        self.assertIn("class table", out)
        self.assertIn("enumx", out)
        self.assertIn("enum-1", out)

    def test_main_table_loop_survives_a_scalar_b(self):
        out = self._run_main([rec(b=4)] + [rec()] * 11)
        self.assertIn("class table", out)
        self.assertIn("binds=1", out)


if __name__ == "__main__":
    unittest.main()
