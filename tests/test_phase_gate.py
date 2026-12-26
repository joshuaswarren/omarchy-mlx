# SPDX-License-Identifier: Apache-2.0
"""`<think>` phase gating, optimistic-lag rewind and the wo_a-into-wo_b fold (WB #260)."""

from __future__ import annotations

import math
import random
import sys
import unittest

from omarchy_mlx import phase_gate
from omarchy_mlx.phase_gate import (
    PHASE_POST,
    PHASE_PRE,
    PHASE_THINK,
    THINK_CLOSE,
    THINK_OPEN,
    ThinkPhaseGate,
    fold_wo_a_into_wo_b,
    optimistic_lag,
    rewind_draft,
    scan_think_phase,
)


class TestThinkPhaseGate(unittest.TestCase):
    def test_starts_closed_before_any_think_tag(self):
        gate = ThinkPhaseGate()
        self.assertEqual(gate.phase, PHASE_PRE)
        self.assertFalse(gate.in_think)
        self.assertFalse(gate.draft_allowed)
        self.assertEqual(gate.feed("hello"), PHASE_PRE)
        self.assertEqual(gate.flips, 0)

    def test_open_tag_opens_the_draft_and_close_tag_closes_it(self):
        gate = ThinkPhaseGate()
        self.assertEqual(gate.feed(THINK_OPEN), PHASE_THINK)
        self.assertTrue(gate.in_think)
        self.assertTrue(gate.draft_allowed)
        self.assertEqual(gate.feed(" step one"), PHASE_THINK)
        self.assertEqual(gate.feed(THINK_CLOSE), PHASE_POST)
        self.assertFalse(gate.in_think)
        self.assertEqual(gate.feed(" answer"), PHASE_POST)
        self.assertEqual(gate.flips, 2)
        self.assertTrue(gate.saw_open)
        self.assertTrue(gate.saw_close)

    def test_tag_text_before_and_after_in_one_token(self):
        gate = ThinkPhaseGate()
        self.assertEqual(gate.feed("pre" + THINK_OPEN + "mid"), PHASE_THINK)
        self.assertEqual(gate.feed("tail" + THINK_CLOSE + "post"), PHASE_POST)

    def test_tag_split_across_tokens(self):
        gate = ThinkPhaseGate()
        self.assertEqual(gate.feed("<"), PHASE_PRE)
        self.assertEqual(gate.feed("think"), PHASE_PRE)
        self.assertEqual(gate.feed(">body"), PHASE_THINK)
        self.assertEqual(gate.feed("</thi"), PHASE_THINK)
        self.assertEqual(gate.feed("nk>done"), PHASE_POST)

    def test_close_tag_split_after_open_in_same_token(self):
        gate = ThinkPhaseGate()
        self.assertEqual(gate.feed(THINK_OPEN + "</thi"), PHASE_THINK)
        self.assertEqual(gate.feed("nk>"), PHASE_POST)

    def test_post_phase_is_terminal(self):
        gate = ThinkPhaseGate()
        gate.feed(THINK_OPEN + "x" + THINK_CLOSE + "y" + THINK_OPEN)
        self.assertEqual(gate.phase, PHASE_POST)
        self.assertEqual(gate.flips, 2)

    def test_reset_returns_to_the_start(self):
        gate = ThinkPhaseGate()
        gate.feed(THINK_OPEN + "x" + THINK_CLOSE)
        gate.reset()
        self.assertEqual(gate.phase, PHASE_PRE)
        self.assertEqual(gate.flips, 0)
        self.assertFalse(gate.saw_open)
        self.assertFalse(gate.saw_close)

    def test_custom_tags(self):
        gate = ThinkPhaseGate(open_tag="<reason>", close_tag="</reason>")
        self.assertEqual(gate.feed("<reason>q"), PHASE_THINK)
        self.assertEqual(gate.feed("</reason>"), PHASE_POST)

    def test_empty_tag_is_rejected(self):
        with self.assertRaises(ValueError):
            ThinkPhaseGate(open_tag="", close_tag="x")


class TestZeroSyncHostScan(unittest.TestCase):
    def test_scan_counts_tokens_by_starting_phase(self):
        scan = scan_think_phase(["hi", THINK_OPEN, "a", "b", THINK_CLOSE, "z"])
        self.assertEqual(scan.phase, PHASE_POST)
        self.assertFalse(scan.in_think)
        self.assertEqual(scan.tokens_scanned, 6)
        self.assertEqual(scan.tokens_in_think, 3)   # "<think>", "a", "b"
        self.assertEqual(scan.tokens_outside, 3)    # "hi", "</think>", "z"
        self.assertEqual(scan.flips, 2)
        self.assertTrue(scan.saw_open)
        self.assertTrue(scan.saw_close)

    def test_scan_still_inside_think_allows_drafting(self):
        scan = scan_think_phase(["<think>", "one", "two"])
        self.assertEqual(scan.phase, PHASE_THINK)
        self.assertTrue(scan.in_think)
        self.assertTrue(scan.draft_allowed)
        self.assertEqual(scan.tokens_in_think, 2)
        self.assertEqual(scan.tokens_outside, 1)

    def test_scan_of_no_tokens_is_closed(self):
        scan = scan_think_phase([])
        self.assertEqual(scan.tokens_scanned, 0)
        self.assertEqual(scan.phase, PHASE_PRE)
        self.assertFalse(scan.draft_allowed)

    def test_module_imports_and_scans_without_mlx(self):
        import importlib
        from unittest import mock

        import omarchy_mlx.phase_gate as phase_gate

        with mock.patch.dict(sys.modules, {"mlx": None, "mlx.core": None}):
            reloaded = importlib.reload(phase_gate)
        scan = reloaded.scan_think_phase(["<think>", "x"])
        self.assertTrue(scan.in_think)

    def test_scan_is_zero_sync_and_never_imports_mlx(self):
        saved = {name: sys.modules.get(name) for name in ("mlx", "mlx.core")}
        sys.modules["mlx"] = None
        sys.modules["mlx.core"] = None
        try:
            scan = scan_think_phase(["<think>", "x", "</think>"])
        finally:
            for name, module in saved.items():
                if module is None:
                    sys.modules.pop(name, None)
                else:
                    sys.modules[name] = module
        self.assertEqual(scan.tokens_scanned, 3)
        self.assertEqual(scan.phase, PHASE_POST)


class TestOptimisticLagRewind(unittest.TestCase):
    def test_optimistic_lag_is_num_draft_tokens_plus_one(self):
        self.assertEqual(optimistic_lag(0), 1)
        self.assertEqual(optimistic_lag(4), 5)
        self.assertEqual(optimistic_lag(15), 16)

    def test_negative_draft_count_is_rejected(self):
        with self.assertRaises(ValueError):
            optimistic_lag(-1)

    def test_rewind_drops_the_optimistic_lag(self):
        drafts = list("abcdef")
        # num_draft_tokens=2 -> lag 3 -> keep the first three drafts
        self.assertEqual(rewind_draft(drafts, 2), ["a", "b", "c"])

    def test_rewind_clamps_to_an_empty_draft(self):
        self.assertEqual(rewind_draft(["a", "b"], 7), [])
        self.assertEqual(rewind_draft([], 0), [])


class TestAlgebraicLoraFold(unittest.TestCase):
    def test_fold_is_w_transpose_times_a(self):
        w_wo_a = [[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]]   # (k=2, n=3)
        a_wo_b = [[1.0, 2.0], [3.0, 4.0]]             # (k=2, m=2)
        got = fold_wo_a_into_wo_b(w_wo_a, a_wo_b)
        # W^T = [[1, 4], [2, 5], [3, 6]]
        self.assertEqual(got, [[13.0, 18.0], [17.0, 24.0], [21.0, 30.0]])

    def test_fold_with_identity_a_is_transpose(self):
        w = [[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]]      # (k=3, n=2)
        ident = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]
        self.assertEqual(
            fold_wo_a_into_wo_b(w, ident),
            [[1.0, 3.0, 5.0], [2.0, 4.0, 6.0]],
        )

    def test_fold_shape_mismatch_is_rejected(self):
        with self.assertRaises(ValueError):
            fold_wo_a_into_wo_b([[1.0, 2.0]], [[1.0], [2.0]])

    def test_fold_rejects_ragged_rows(self):
        with self.assertRaises(ValueError):
            fold_wo_a_into_wo_b([[1.0, 2.0], [3.0]], [[1.0], [2.0]])

    def test_fold_matches_scalar_bit_for_bit(self):
        def same(x, y):
            return all(
                (a == b) or (math.isnan(a) and math.isnan(b))
                for rx, ry in zip(x, y)
                for a, b in zip(rx, ry)
            )

        rng = random.Random(3)
        for k, n, m in ((1, 1, 1), (3, 4, 5), (17, 9, 33), (64, 64, 8)):
            w = [
                [rng.choice([0.0, -0.0, rng.uniform(-2, 2)]) for _ in range(n)]
                for _ in range(k)
            ]
            a = [[rng.uniform(-1, 1) for _ in range(m)] for _ in range(k)]
            self.assertTrue(
                same(
                    fold_wo_a_into_wo_b(w, a),
                    phase_gate._fold_wo_a_into_wo_b_ref(w, a),
                ),
                (k, n, m),
            )

    def test_fold_matches_scalar_with_non_finite_a(self):
        def same(x, y):
            return all(
                (a == b) or (math.isnan(a) and math.isnan(b))
                for rx, ry in zip(x, y)
                for a, b in zip(rx, ry)
            )

        w = [[0.0, 1.5], [2.0, 0.0], [0.0, 0.0]]
        a = [[math.inf, -math.inf], [math.nan, 1.0], [3.0, 4.0]]
        self.assertTrue(
            same(
                fold_wo_a_into_wo_b(w, a),
                phase_gate._fold_wo_a_into_wo_b_ref(w, a),
            )
        )
        w = [[-0.0, 0.0], [0.0, -1.0]]
        a = [[-1.0, 2.0], [0.0, -0.0]]
        self.assertTrue(
            same(
                fold_wo_a_into_wo_b(w, a),
                phase_gate._fold_wo_a_into_wo_b_ref(w, a),
            )
        )


if __name__ == "__main__":
    unittest.main()
