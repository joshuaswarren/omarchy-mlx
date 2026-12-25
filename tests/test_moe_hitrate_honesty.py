# Copyright © 2026 Joshua Warren / mlx-omarchy contributors.
# SPDX-License-Identifier: MIT
"""Offline coverage for the multi-turn MoE expert-hit-rate honesty guard."""

import importlib.util
import pathlib
import sys
import unittest

REPO = pathlib.Path(__file__).resolve().parent.parent
_SPEC = importlib.util.spec_from_file_location(
    "_omarchy_moe_hitrate_honesty_under_test",
    REPO / "overlay" / "python" / "mlx" / "_omarchy_moe_hitrate_honesty.py")
_mod = importlib.util.module_from_spec(_SPEC)
sys.modules[_SPEC.name] = _mod
_SPEC.loader.exec_module(_mod)

T = _mod.TurnHitRate
rate = _mod.honest_hit_rate


def turn(n, matched, routed=256):
    return T(prompt=f"turn-{n}", matched=matched, routed=routed)


class TestSinglePromptWarmLoop(unittest.TestCase):
    def test_one_prompt_replayed_is_the_illusion(self):
        got = rate([turn(1, 250) for _ in range(20)])
        self.assertIsNone(got.rate)
        self.assertEqual(_mod.SINGLE_PROMPT_WARM_LOOP, got.reason)
        self.assertEqual(20, got.turns)

    def test_one_prompt_once_is_also_the_illusion(self):
        got = rate([turn(1, 250)])
        self.assertIsNone(got.rate)
        self.assertEqual(_mod.SINGLE_PROMPT_WARM_LOOP, got.reason)

    def test_two_distinct_prompts_still_too_few(self):
        got = rate([turn(1, 250), turn(2, 240)])
        self.assertIsNone(got.rate)
        self.assertEqual(_mod.TOO_FEW_DISTINCT_TURNS, got.reason)

    def test_empty_run_names_the_illusion(self):
        got = rate([])
        self.assertIsNone(got.rate)
        self.assertEqual(_mod.SINGLE_PROMPT_WARM_LOOP, got.reason)

    def test_replays_dominating_three_prompts_still_refused(self):
        # A replayed 100x plus B and C once each has three distinct prompts;
        # the old distinct-only check would aggregate a mostly-warm rate.
        turns = [T("a", 256, 256) for _ in range(100)] + [T("b", 32, 64),
                                                          T("c", 32, 64)]
        got = rate(turns)
        self.assertIsNone(got.rate)
        self.assertIn("'a' appears 100 times", got.reason)
        self.assertIn("max 1", got.reason)

    def test_a_replay_is_a_warm_loop_not_a_boundary(self):
        # One replay of 'a' amid distinct b and c used to aggregate as
        # multi-turn traffic; a replay only measures the warm loop.
        turns = [T("a", 128, 256), T("a", 128, 256),
                 T("b", 32, 64), T("c", 32, 64)]
        got = rate(turns)
        self.assertIsNone(got.rate)
        self.assertIn("'a' appears 2 times", got.reason)
        self.assertIn("max 1", got.reason)


class TestHonestAggregation(unittest.TestCase):
    def test_three_distinct_turns_aggregate_slot_weighted(self):
        got = rate([turn(1, 200), turn(2, 100), turn(3, 50)])
        self.assertIsNone(got.reason)
        self.assertEqual(3, got.turns)
        self.assertAlmostEqual(350 / 768, got.rate)

    def test_slot_weighted_not_mean_of_turn_rates(self):
        # Equal routed counts make weighting invisible, so give the turns
        # different weights: a heavy turn and two thin (but >= floor) ones.
        got = rate([T("a", 256, 256), T("b", 32, 64), T("c", 32, 64)])
        # Slot-weighted: 320 / 384. The mean of per-turn rates would be
        # (1.0 + 0.5 + 0.5) / 3 — a different number the guard must not publish.
        self.assertAlmostEqual(320 / 384, got.rate)
        self.assertNotAlmostEqual((1.0 + 0.5 + 0.5) / 3, got.rate)

    def test_min_slots_boundary(self):
        thin = [T("a", 64, 64), T("b", 32, 64), T("c", 16, 64)]
        self.assertIsNone(rate(thin).reason)  # exactly the floor is honest
        got = rate([T("a", 32, 63), T("b", 32, 64), T("c", 32, 64)])
        self.assertEqual(_mod.TURN_TOO_THIN, got.reason)


class TestValidation(unittest.TestCase):
    def test_matched_over_routed_is_a_bug_not_a_rate(self):
        with self.assertRaises(ValueError):
            rate([turn(1, 300)])

    def test_non_list_and_malformed_turns_are_refused(self):
        with self.assertRaises(ValueError):
            rate("not-a-list")
        with self.assertRaises(ValueError):
            rate(["not-a-turn"])
        with self.assertRaises(ValueError):
            rate([T("", 1, 2)])
        with self.assertRaises(ValueError):
            rate([T("a", True, 2)])
        with self.assertRaises(ValueError):
            rate([T("a", -1, 2)])
        with self.assertRaises(ValueError):
            rate([T("a", 1, 0)])

    def test_never_invents_a_number(self):
        for turns in ([], [turn(1, 250)], [turn(1, 250), turn(2, 240)]):
            self.assertIsNone(rate(turns).rate)
            self.assertIsNotNone(rate(turns).reason)


if __name__ == "__main__":
    unittest.main()
