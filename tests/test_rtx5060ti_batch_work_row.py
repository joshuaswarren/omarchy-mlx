# Copyright © 2026 Joshua Warren / mlx-omarchy contributors.
# SPDX-License-Identifier: MIT
"""RTX 5060 Ti kBatchWorkCalibration row (receipts/2026-12-18-rtx5060ti-batch-work-30000).

The row is scheduling only: every submission waits on the previous one, so a different budget changes where submissions are
cut and never what a kernel computes. These checks pin the row, the comment that documents it, and the runtime assertions
that guard it to one value, because they drifted apart once: the comment and the receipt said 20000 while the code and the
runtime assertion said 15000, and nothing failed.
"""

import pathlib
import re
import unittest

REPO = pathlib.Path(__file__).resolve().parent.parent
OMARCHY = REPO / "overlay" / "mlx" / "backend" / "omarchy"
ENCODER_H = (OMARCHY / "encoder.h").read_text(encoding="utf-8")
RUNTIME = (REPO / "overlay" / "tests" / "omarchy" / "test_runtime.cpp").read_text(encoding="utf-8")

BOARD = "RTX 5060 Ti"
FULL_NAME = "NVIDIA GeForce RTX 5060 Ti"
ROW = re.compile(r'\{"' + BOARD + r'",\s*(\d+),\s*(\d+),\s*(\d+),\s*(\d+)\},[ \t]*//([^\n]*)')


def _row():
    rows = ROW.findall(ENCODER_H)
    assert len(rows) == 1, f"expected exactly one {BOARD} row, found {len(rows)}"
    *fields, comment = rows[0]
    return tuple(int(f) for f in fields), comment


def _runtime(fn: str) -> int:
    m = re.search(r"calibrated_" + fn + r'\("' + FULL_NAME + r'"\)\s*==\s*(\d+)', RUNTIME)
    assert m, f"runtime assertion for {fn} not found"
    return int(m.group(1))


class Rtx5060TiBatchWorkRow(unittest.TestCase):
    def test_row_fields(self):
        fields, _ = _row()
        # dense decode, prefill, nvfp4 MoE decode, affine-Q4 MoE decode
        self.assertEqual(fields, (30000, 3000, 80000, 20000))

    def test_comment_states_the_value_the_code_carries(self):
        fields, comment = _row()
        # the first bare token is the live value; later ones (prefill_budget=, moe_decode_budget=) carry a name prefix
        stated = re.search(r"(?<![A-Za-z_])budget=(\d+)", comment)
        assert stated, "the row comment must state its budget"
        self.assertEqual(int(stated.group(1)), fields[0])

    def test_comment_states_the_prefill_value_the_code_carries(self):
        fields, comment = _row()
        stated = re.search(r"prefill_budget=(\d+)", comment)
        assert stated, "the row comment must state its prefill budget"
        self.assertEqual(int(stated.group(1)), fields[1])

    def test_comment_names_the_receipts(self):
        _, comment = _row()
        self.assertIn("receipts/2026-12-18-rtx5060ti-batch-work-30000", comment)
        self.assertIn("receipts/2026-12-18-rtx5060ti-prefill-budget-3000", comment)

    def test_runtime_assertions_match_the_row(self):
        fields, _ = _row()
        self.assertEqual(
            (
                _runtime("batch_work"),
                _runtime("prefill_batch_work"),
                _runtime("moe_decode_batch_work"),
                _runtime("moe_q4_decode_batch_work"),
            ),
            fields,
        )

    def test_receipt_directory_exists(self):
        for name in ("2026-12-18-rtx5060ti-batch-work-30000", "2026-12-18-rtx5060ti-prefill-budget-3000"):
            self.assertTrue((REPO / "receipts" / name).is_dir(), name)


if __name__ == "__main__":
    unittest.main()
