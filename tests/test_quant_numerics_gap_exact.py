"""A known quant gap must not excuse additional failures or a crash."""

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts/ci"))
from quant_dispatch_parity import judge_gap


GAP = {"id": "q4-g64-n-decode", "kind": "numerics", "dispatched": ["^QmmVecSubgroupBF16$"]}
ROW = {"id": GAP["id"], "vulkan": {"require": ["^QmmVec"], "forbid": ["^Matmul"]}}
DISPATCH = {"QmmVecSubgroupBF16", "CastBF16F32"}
BOUND = ("/build/overlay/tests/omarchy/test_quant_dispatch_parity.cpp:230: ERROR: "
         "CHECK( max_diff <= bound ) is NOT correct!\n")
SUMMARY = "[doctest] test cases: 1 | 0 passed | 1 failed | 17 skipped\n"
ASSERTIONS = "[doctest] assertions: 131 | 130 passed | 1 failed |\n"
EXPECTED = BOUND + SUMMARY + ASSERTIONS


class ExactNumericsGapTests(unittest.TestCase):
    def test_exactly_the_bound_failure_is_still_known(self):
        self.assertEqual(judge_gap(GAP, ROW, EXPECTED, 1, DISPATCH), [])

    def test_a_bound_message_cannot_excuse_abnormal_process_exit(self):
        for exit_status in (-11, 2, 137):
            with self.subTest(exit_status=exit_status):
                errors = judge_gap(GAP, ROW, EXPECTED, exit_status, DISPATCH)
                self.assertTrue(any("recorded numerics bound" in error for error in errors), errors)

    def test_another_failing_assertion_cannot_hide_behind_the_bound(self):
        other = "/build/test_quant_dispatch_parity.cpp:250: ERROR: CHECK( buffer_ok ) is NOT correct!\n"
        output = BOUND + other + SUMMARY + "[doctest] assertions: 132 | 130 passed | 2 failed |\n"
        errors = judge_gap(GAP, ROW, output, 1, DISPATCH)
        self.assertTrue(any("recorded numerics bound" in error for error in errors), errors)

    def test_partial_or_wrong_doctest_transcripts_do_not_qualify(self):
        variants = {
            "no_summary": BOUND,
            "no_assertion_summary": BOUND + SUMMARY,
            "second_case": EXPECTED.replace("cases: 1 | 0 passed", "cases: 2 | 1 passed"),
            "skip_notice": "Skipping: missing device\n" + EXPECTED,
            "inconsistent_counts": EXPECTED.replace("130 passed", "129 passed"),
            "marker_is_only_logged": "  logged: " + BOUND + SUMMARY + ASSERTIONS,
        }
        for name, output in variants.items():
            with self.subTest(name=name):
                errors = judge_gap(GAP, ROW, output, 1, DISPATCH)
                self.assertTrue(any("recorded numerics bound" in error for error in errors), errors)

    def test_a_valid_transcript_does_not_replace_dispatch_evidence(self):
        self.assertTrue(judge_gap(GAP, ROW, EXPECTED, 1, {"MatmulBF16"}))
        self.assertTrue(judge_gap(GAP, ROW, EXPECTED, 1, None))


if __name__ == "__main__":
    unittest.main()
