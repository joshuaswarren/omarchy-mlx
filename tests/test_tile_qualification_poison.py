# Copyright © 2026 Joshua Warren / mlx-omarchy contributors.
# SPDX-License-Identifier: MIT
"""Offline coverage for the startup poisoned-buffer tile qualification
contract (WB #359 port; dispatch is a CPU emulator here — no GPU)."""

import importlib.util
import pathlib
import struct
import sys
import unittest

REPO = pathlib.Path(__file__).resolve().parent.parent
_SPEC = (REPO / "overlay" / "python" / "mlx"
         / "_omarchy_tile_qualification.py")
_spec_loader = importlib.util.spec_from_file_location(
    "_omarchy_tile_qualification_under_test", _SPEC)
qual = importlib.util.module_from_spec(_spec_loader)
# Register before exec: dataclass resolution looks the module up in
# sys.modules by name while the class body is still running.
sys.modules[_spec_loader.name] = qual
_spec_loader.loader.exec_module(qual)


def _decision(group_id, tier, payload, dtype="integer"):
    return qual.Decision(group_id, tier, dtype, len(payload), payload)


class TestSentinels(unittest.TestCase):
    def test_startup_sentinel_content(self):
        self.assertEqual(qual.poison_sentinel(4), b"\xff\xff\xff\xff")
        self.assertEqual(qual.poison_sentinel(0), b"")
        self.assertEqual(qual.poison_sentinel(2, byte=0x00), b"\x00\x00")

    def test_sentinel_rejects_bad_inputs(self):
        with self.assertRaises(ValueError):
            qual.poison_sentinel(-1)
        with self.assertRaises(ValueError):
            qual.poison_sentinel(1, byte=256)
        with self.assertRaises(ValueError):
            qual.poison_sentinel(1, byte=-1)

    def test_tuning_pair_alternates_a5_and_5a(self):
        pair = qual.poison_sentinel_pair(6)
        self.assertEqual(pair, b"\xa5\x5a\xa5\x5a\xa5\x5a")
        # The pair exists so a kernel writing one constant byte cannot
        # half-match the sentinel.
        self.assertNotEqual(pair[:1], pair[1:2])


class TestPayloads(unittest.TestCase):
    def test_integer_payload_round_trip(self):
        payload = qual.integer_payload([0, 1, 0xDEADBEEF, 0xFFFFFFFF])
        self.assertEqual(len(payload), 16)
        self.assertEqual(payload[4:8], b"\x00\x00\x00\x01")
        self.assertEqual(payload[8:12], b"\xde\xad\xbe\xef")

    def test_integer_payload_rejects_out_of_range(self):
        with self.assertRaises(ValueError):
            qual.integer_payload([-1])
        with self.assertRaises(ValueError):
            qual.integer_payload([0x100000000])

    def test_half_payload_exact_bits(self):
        self.assertEqual(qual.half_payload([1.0]), b"\x3f\x80")
        self.assertEqual(qual.half_payload([1.5]), b"\x3f\xc0")
        self.assertEqual(qual.half_payload([0.0]), b"\x00\x00")

    @staticmethod
    def _f32(word):
        return struct.unpack(">f", struct.pack(">I", word))[0]

    def test_bf16_rounding_half_even(self):
        # Low half 0x7fff: truncates down.
        self.assertEqual(qual.bf16_bits(self._f32(0x3F807FFF)), 0x3F80)
        # Exactly the 0x8000 tie with an even retained mantissa: stays.
        self.assertEqual(qual.bf16_bits(self._f32(0x3F808000)), 0x3F80)
        # Above the tie: rounds up.
        self.assertEqual(qual.bf16_bits(self._f32(0x3F808001)), 0x3F81)
        # Tie with an odd retained mantissa: rounds up to even.
        self.assertEqual(qual.bf16_bits(self._f32(0x3F818000)), 0x3F82)

    def test_bf16_from_bits_round_trip(self):
        for bits in (0x0000, 0x3F80, 0x3FC0, 0x4000, 0xBC00, 0x7F80):
            self.assertEqual(qual.bf16_bits(qual.bf16_from_bits(bits)),
                             bits)


class TestClassifyCase(unittest.TestCase):
    def test_pass(self):
        expected = qual.integer_payload([1, 2, 3])
        verdict, bad = qual.classify_case(
            expected, expected, qual.poison_sentinel(len(expected)))
        self.assertEqual(verdict, qual.VERDICT_PASS)
        self.assertIsNone(bad)

    def test_poison_left_when_never_written(self):
        expected = qual.integer_payload([1, 2, 3])
        sentinel = qual.poison_sentinel(len(expected))
        verdict, bad = qual.classify_case(expected, sentinel, sentinel)
        self.assertEqual(verdict, qual.VERDICT_POISON_LEFT)
        self.assertEqual(bad, 0)

    def test_mismatch_on_wrong_byte(self):
        expected = qual.integer_payload([1, 2, 3])
        produced = bytearray(expected)
        produced[5] = 0x2A  # wrong value, not the sentinel
        verdict, bad = qual.classify_case(
            expected, bytes(produced), qual.poison_sentinel(len(expected)))
        self.assertEqual(verdict, qual.VERDICT_MISMATCH)
        self.assertEqual(bad, 5)

    def test_mismatch_takes_priority_over_poison(self):
        # A partially-written buffer with garbage and sentinel bytes
        # reports the corruption, not the gap.
        expected = qual.integer_payload([1, 2, 3])
        produced = bytearray(qual.poison_sentinel(len(expected)))
        produced[1] = expected[1]
        produced[9] = 0x11
        verdict, bad = qual.classify_case(
            expected, bytes(produced), qual.poison_sentinel(len(expected)))
        self.assertEqual(verdict, qual.VERDICT_MISMATCH)
        self.assertEqual(bad, 9)

    def test_size_mismatch_rejected(self):
        expected = qual.integer_payload([1, 2, 3])
        with self.assertRaises(ValueError):
            qual.classify_case(expected, expected[:-1],
                               qual.poison_sentinel(len(expected) - 1))


class TestRunCase(unittest.TestCase):
    def test_emulated_correct_dispatch_passes(self):
        payload = qual.integer_payload([7, 8, 9])
        case = _decision(3, qual.TIER_NATIVE, payload)

        def dispatch(g, t, n, buffer):
            buffer[:] = payload

        report = qual.run_case(case, dispatch)
        self.assertTrue(report.passed)
        self.assertEqual(report.group_id, 3)
        self.assertEqual(report.tier, qual.TIER_NATIVE)

    def test_unwritten_dispatch_reports_poison_left(self):
        payload = qual.integer_payload([7, 8, 9])
        case = _decision(0, qual.TIER_BLOCK_8X8, payload)
        report = qual.run_case(case, lambda g, t, n, buffer: None)
        self.assertEqual(report.verdict, qual.VERDICT_POISON_LEFT)
        self.assertFalse(report.passed)

    def test_corrupting_dispatch_reports_mismatch(self):
        payload = qual.integer_payload([7, 8, 9])

        def dispatch(g, t, n, buffer):
            # Prove the dispatch ran and wrote, just wrongly.
            self.assertEqual((g, t, n),
                             (0, qual.TIER_BLOCK_8X8, len(payload)))
            buffer[:] = payload
            buffer[0] ^= 0x01

        report = qual.run_case(_decision(0, qual.TIER_BLOCK_8X8, payload),
                               dispatch)
        self.assertEqual(report.verdict, qual.VERDICT_MISMATCH)

    def test_custom_sentinel_byte(self):
        payload = qual.integer_payload([1, 2])
        case = _decision(1, qual.TIER_PORTABLE, payload)
        report = qual.run_case(
            case, lambda g, t, n, buffer: None, 0x5A)
        self.assertEqual(report.verdict, qual.VERDICT_POISON_LEFT)

    def test_buffer_arrives_pre_poisoned(self):
        """The contract owns the buffer: dispatch gets sentinel bytes."""
        payload = qual.integer_payload([1, 2])
        seen = {}

        def dispatch(g, t, n, buffer):
            seen["contents"] = bytes(buffer)

        qual.run_case(_decision(1, qual.TIER_PORTABLE, payload), dispatch)
        self.assertEqual(seen["contents"], qual.poison_sentinel(len(payload)))

    def test_stale_buffer_cannot_fake_a_pass(self):
        """A dispatcher returning its own old bytes must NOT pass.

        Regression for the w17 finding: the old protocol let a
        dispatcher return a buffer that was never poisoned, so a
        kernel writing nothing reused the previous run's bytes and
        passed. The contract-owned poisoned buffer makes that a
        poison-left failure.
        """
        payload = qual.integer_payload([1, 2, 3])

        def stale_dispatcher(g, t, n, buffer):
            return payload  # ignores the poisoned buffer entirely

        report = qual.run_case(_decision(0, qual.TIER_NATIVE, payload),
                               stale_dispatcher)
        self.assertEqual(report.verdict, qual.VERDICT_POISON_LEFT)
        self.assertFalse(report.passed)


class TestRunQualificationPlan(unittest.TestCase):
    def _plan(self):
        payloads = {g: qual.integer_payload([g, g + 1, g + 2])
                    for g in range(qual.GROUP_COUNT)}
        decisions = []
        for g in range(qual.GROUP_COUNT):
            for tier in qual.TIERS:
                decisions.append(_decision(g, tier, payloads[g]))
        return decisions

    def _dispatch_recorder(self, ok=(qual.TIER_NATIVE, qual.TIER_BLOCK_8X8,
                                    qual.TIER_PORTABLE)):
        order = []

        def dispatch(group, tier, nbytes, buffer):
            order.append((group, tier))
            if tier in ok:
                buffer[:] = qual.integer_payload([group, group + 1,
                                                  group + 2])

        return dispatch, order

    def test_all_tiers_pass_runs_all_groups(self):
        dispatch, order = self._dispatch_recorder()
        reports = qual.run_qualification(self._plan(), dispatch,
                                         alternate=False)
        self.assertEqual(len(reports), qual.GROUP_COUNT * len(qual.TIERS))
        self.assertTrue(all(r.passed for r in reports))

    def test_alternation_reverses_tier_order_on_odd_groups(self):
        dispatch, order = self._dispatch_recorder()
        qual.run_qualification(self._plan(), dispatch, alternate=True)
        even = [t for (g, t) in order if g == 0]
        odd = [t for (g, t) in order if g == 1]
        self.assertEqual(even, list(qual.TIERS))
        self.assertEqual(odd, list(reversed(qual.TIERS)))

    def test_verdicts_independent_of_alternation(self):
        for ok in ({qual.TIER_NATIVE}, {qual.TIER_BLOCK_8X8},
                   {qual.TIER_PORTABLE}, set()):
            dispatch, _ = self._dispatch_recorder(ok=tuple(ok))
            flat = qual.run_qualification(self._plan(), dispatch,
                                          alternate=False)
            dispatch, _ = self._dispatch_recorder(ok=tuple(ok))
            alt = qual.run_qualification(self._plan(), dispatch,
                                         alternate=True)
            # Reports come back in dispatch order, which alternation
            # intentionally permutes; the (group, tier, verdict) facts
            # must match exactly.
            self.assertEqual(
                sorted((r.group_id, r.tier, r.verdict) for r in flat),
                sorted((r.group_id, r.tier, r.verdict) for r in alt))

    def test_native_fails_everywhere_when_emulator_writes_poison(self):
        dispatch, _ = self._dispatch_recorder(ok=(qual.TIER_BLOCK_8X8,
                                                  qual.TIER_PORTABLE))
        reports = qual.run_qualification(self._plan(), dispatch,
                                         alternate=False)
        native = [r for r in reports if r.tier == qual.TIER_NATIVE]
        self.assertTrue(all(r.verdict == qual.VERDICT_POISON_LEFT
                            for r in native))


class TestSelectBackend(unittest.TestCase):
    def _reports(self, native_pass, block_pass, portable_pass):
        reports = []
        payload = qual.integer_payload([1])
        for tier, ok in ((qual.TIER_NATIVE, native_pass),
                         (qual.TIER_BLOCK_8X8, block_pass),
                         (qual.TIER_PORTABLE, portable_pass)):
            case = _decision(0, tier, payload)
            verdict = qual.VERDICT_PASS if ok else qual.VERDICT_POISON_LEFT
            reports.append(qual.CaseReport(0, tier, verdict))
        return reports

    def test_passing_native_keeps_priority(self):
        chosen = qual.select_backend(self._reports(True, True, True))
        self.assertEqual(chosen[0], qual.TIER_NATIVE)

    def test_block_promoted_only_above_five_percent(self):
        timings = {(0, qual.TIER_BLOCK_8X8): 0.94,
                   (0, qual.TIER_PORTABLE): 1.0}
        chosen = qual.select_backend(self._reports(False, True, True),
                                     timings)
        self.assertEqual(chosen[0], qual.TIER_BLOCK_8X8)

    def test_exactly_five_percent_is_not_promotion(self):
        timings = {(0, qual.TIER_BLOCK_8X8): 0.95,
                   (0, qual.TIER_PORTABLE): 1.0}
        chosen = qual.select_backend(self._reports(False, True, True),
                                     timings)
        self.assertEqual(chosen[0], qual.TIER_PORTABLE)

    def test_small_block_win_stays_portable(self):
        timings = {(0, qual.TIER_BLOCK_8X8): 0.97,
                   (0, qual.TIER_PORTABLE): 1.0}
        chosen = qual.select_backend(self._reports(False, True, True),
                                     timings)
        self.assertEqual(chosen[0], qual.TIER_PORTABLE)

    def test_failing_block_falls_to_portable(self):
        chosen = qual.select_backend(self._reports(False, False, True))
        self.assertEqual(chosen[0], qual.TIER_PORTABLE)

    def test_nothing_passing_is_unqualified(self):
        chosen = qual.select_backend(self._reports(False, False, False))
        self.assertEqual(chosen[0], "unqualified")

    def test_per_group_decisions_are_independent(self):
        reports = []
        payload = qual.integer_payload([1])
        # Group 0: native passes. Group 1: native fails, block wins
        # big. Group 2: nothing passes.
        for group, ok in ((0, True), (1, False), (2, False)):
            reports.append(qual.CaseReport(
                group, qual.TIER_NATIVE,
                qual.VERDICT_PASS if ok else qual.VERDICT_POISON_LEFT))
        reports.append(qual.CaseReport(1, qual.TIER_BLOCK_8X8,
                                       qual.VERDICT_PASS))
        reports.append(qual.CaseReport(2, qual.TIER_BLOCK_8X8,
                                       qual.VERDICT_POISON_LEFT))
        reports.append(qual.CaseReport(0, qual.TIER_BLOCK_8X8,
                                       qual.VERDICT_PASS))
        timings = {(1, qual.TIER_BLOCK_8X8): 0.5,
                   (1, qual.TIER_PORTABLE): 1.0,
                   (2, qual.TIER_BLOCK_8X8): 0.5,
                   (2, qual.TIER_PORTABLE): 1.0}
        reports.append(qual.CaseReport(0, qual.TIER_PORTABLE,
                                       qual.VERDICT_PASS))
        reports.append(qual.CaseReport(1, qual.TIER_PORTABLE,
                                       qual.VERDICT_PASS))
        reports.append(qual.CaseReport(2, qual.TIER_PORTABLE,
                                       qual.VERDICT_POISON_LEFT))
        chosen = qual.select_backend(reports, timings)
        self.assertEqual(chosen[0], qual.TIER_NATIVE)
        self.assertEqual(chosen[1], qual.TIER_BLOCK_8X8)
        self.assertEqual(chosen[2], "unqualified")


class TestSelectSharedLayout(unittest.TestCase):
    def _all_groups_reports(self, block_ok_all, portable_ok=True,
                            block_slow_group=None):
        reports = []
        for group in range(qual.GROUP_COUNT):
            block_ok = block_ok_all and group != block_slow_group
            reports.append(qual.CaseReport(
                group, qual.TIER_NATIVE, qual.VERDICT_POISON_LEFT))
            reports.append(qual.CaseReport(
                group, qual.TIER_BLOCK_8X8,
                qual.VERDICT_PASS if block_ok else qual.VERDICT_POISON_LEFT))
            reports.append(qual.CaseReport(
                group, qual.TIER_PORTABLE,
                qual.VERDICT_PASS if portable_ok else
                qual.VERDICT_POISON_LEFT))
        return reports

    def _fast_block_timings(self, groups=qual.GROUP_COUNT, ratio=0.85):
        timings = {}
        for group in range(groups):
            timings[(group, qual.TIER_BLOCK_8X8)] = 0.85
            timings[(group, qual.TIER_PORTABLE)] = 1.0
        return timings

    def test_shared_block_when_all_pass_and_fast_enough(self):
        chosen = qual.select_shared_layout(
            self._all_groups_reports(block_ok_all=True),
            self._fast_block_timings())
        self.assertEqual(chosen, qual.TIER_BLOCK_8X8)

    def test_one_slow_group_blocks_shared_block(self):
        timings = self._fast_block_timings()
        timings[(7, qual.TIER_BLOCK_8X8)] = 0.95  # only 5%: under 10%
        chosen = qual.select_shared_layout(
            self._all_groups_reports(block_ok_all=True), timings)
        # Native failed everywhere and block-8x8 did not win shared:
        # the per-group decision decides, never a forced portable.
        self.assertIsNone(chosen)

    def test_exactly_ten_percent_is_not_enough(self):
        timings = self._fast_block_timings()
        timings[(3, qual.TIER_BLOCK_8X8)] = 0.90  # exactly 10%
        chosen = qual.select_shared_layout(
            self._all_groups_reports(block_ok_all=True), timings)
        self.assertIsNone(chosen)

    def test_block_failing_one_group_rejects_shared(self):
        chosen = qual.select_shared_layout(
            self._all_groups_reports(block_ok_all=True,
                                     block_slow_group=5),
            self._fast_block_timings())
        self.assertIsNone(chosen)

    def test_passing_native_anywhere_blocks_shared_shortcut(self):
        """Regression for the w17 finding: a shared decision must not
        take a passing native tier away. All three tiers pass, block
        only 2% faster: the healthy machine stays native."""
        reports = []
        timings = {}
        for group in range(qual.GROUP_COUNT):
            for tier, ok in ((qual.TIER_NATIVE, True),
                             (qual.TIER_BLOCK_8X8, True),
                             (qual.TIER_PORTABLE, True)):
                reports.append(qual.CaseReport(
                    group, tier,
                    qual.VERDICT_PASS if ok else qual.VERDICT_POISON_LEFT))
            timings[(group, qual.TIER_BLOCK_8X8)] = 0.98
            timings[(group, qual.TIER_PORTABLE)] = 1.0
            timings[(group, qual.TIER_NATIVE)] = 1.0
        self.assertIsNone(qual.select_shared_layout(reports, timings))
        decision = qual.startup_decision(reports, timings)
        self.assertEqual(decision["layout"], "mixed")
        self.assertEqual(
            {decision[g] for g in range(qual.GROUP_COUNT)},
            {qual.TIER_NATIVE})

    def test_passing_native_with_fast_block_stays_native_per_group(self):
        """Block 20% faster but native passing: per-group keeps native."""
        reports = []
        timings = {}
        for group in range(qual.GROUP_COUNT):
            for tier in qual.TIERS:
                reports.append(qual.CaseReport(group, tier,
                                               qual.VERDICT_PASS))
            timings[(group, qual.TIER_BLOCK_8X8)] = 0.80
            timings[(group, qual.TIER_PORTABLE)] = 1.0
        self.assertIsNone(qual.select_shared_layout(reports, timings))
        decision = qual.startup_decision(reports, timings)
        self.assertEqual(decision[0], qual.TIER_NATIVE)

    def test_portable_not_passing_everywhere_gives_none(self):
        chosen = qual.select_shared_layout(
            self._all_groups_reports(block_ok_all=True,
                                     portable_ok=False),
            self._fast_block_timings())
        self.assertIsNone(chosen)

    def test_empty_plan_gives_none(self):
        self.assertIsNone(qual.select_shared_layout([], {}))


class TestCacheKey(unittest.TestCase):
    def test_deterministic_and_order_insensitive(self):
        a = qual.cache_key("v1", "M1-max", "27.2",
                           {"stages": "aaa", "stages-mma": "bbb",
                            "stages-portable": "ccc"})
        b = qual.cache_key("v1", "M1-max", "27.2",
                           {"stages-portable": "ccc", "stages": "aaa",
                            "stages-mma": "bbb"})
        self.assertEqual(a, b)
        self.assertEqual(a.count("\x1f"), 5)

    def test_any_changed_field_changes_the_key(self):
        base = qual_cache_key_args()
        for index in range(4):
            args = list(qual_cache_key_args())
            if index == 3:
                args[index] = dict(args[index])
                args[index]["stages-mma"] = "fff"
            else:
                args[index] = args[index] + "-x"
            changed = qual.cache_key(*args)
            self.assertNotEqual(qual.cache_key(*base), changed)

    def test_rejects_control_characters_and_empty_fields(self):
        with self.assertRaises(ValueError):
            qual.cache_key("v\x1f1", "gpu", "os", {})
        with self.assertRaises(ValueError):
            qual.cache_key("", "gpu", "os", {})
        with self.assertRaises(ValueError):
            qual.cache_key("v", "gpu\n", "os", {})
        with self.assertRaises(ValueError):
            qual.cache_key("v", "gpu", "os", {"lib": ""})

    def test_equals_in_name_cannot_collide_with_value(self):
        """Regression: `{"a=b": "c"}` and `{"a": "b=c"}` once produced
        the same joined field `a=b=c`. Length-prefixed names differ."""
        a = qual.cache_key("v", "gpu", "os", {"a=b": "c"})
        b = qual.cache_key("v", "gpu", "os", {"a": "b=c"})
        self.assertNotEqual(a, b)

    def test_empty_digest_map_rejected(self):
        """Regression: a key without digests would survive a library
        rebuild without re-qualifying."""
        with self.assertRaises(ValueError):
            qual.cache_key("v", "gpu", "os", {})


class TestReportRedaction(unittest.TestCase):
    def test_extra_cannot_override_redacted_host(self):
        """Regression: `extra` merged after the host field used to let
        a caller un-redact the host. Redaction is applied last."""
        payload = qual.report({0: qual.TIER_NATIVE}, [],
                              extra={"host": "omarchy-lab-3"})
        self.assertEqual(payload["host"], "<redacted>")


class TestAlternationStability(unittest.TestCase):
    def test_helper_compares_full_decisions(self):
        a = {0: qual.TIER_NATIVE, "layout": "mixed"}
        self.assertTrue(
            qual.decisions_stable_under_alternation(a, dict(a)))
        self.assertFalse(
            qual.decisions_stable_under_alternation(
                a, {0: qual.TIER_PORTABLE, "layout": "mixed"}))


def qual_cache_key_args():
    return ("v1", "M1-max", "27.2",
            {"stages": "aaa", "stages-mma": "bbb",
             "stages-portable": "ccc"})


class TestStartupDecision(unittest.TestCase):
    def test_shared_layout_overrides_per_group(self):
        reports = []
        timings = {}
        for group in range(qual.GROUP_COUNT):
            reports.append(qual.CaseReport(group, qual.TIER_NATIVE,
                                           qual.VERDICT_POISON_LEFT))
            reports.append(qual.CaseReport(group, qual.TIER_BLOCK_8X8,
                                           qual.VERDICT_PASS))
            reports.append(qual.CaseReport(group, qual.TIER_PORTABLE,
                                           qual.VERDICT_PASS))
            timings[(group, qual.TIER_BLOCK_8X8)] = 0.85
            timings[(group, qual.TIER_PORTABLE)] = 1.0
        decision = qual.startup_decision(reports, timings)
        self.assertEqual(decision["layout"], qual.TIER_BLOCK_8X8)
        self.assertEqual(
            {decision[g] for g in range(qual.GROUP_COUNT)},
            {qual.TIER_BLOCK_8X8})

    def test_mixed_layout_falls_back_to_per_group(self):
        reports = [qual.CaseReport(0, qual.TIER_NATIVE,
                                   qual.VERDICT_PASS)]
        decision = qual.startup_decision(reports)
        self.assertEqual(decision["layout"], "mixed")
        self.assertEqual(decision[0], qual.TIER_NATIVE)

    def test_prefer_shared_false_is_mixed(self):
        reports = []
        timings = {}
        for group in range(qual.GROUP_COUNT):
            reports.append(qual.CaseReport(group, qual.TIER_NATIVE,
                                           qual.VERDICT_POISON_LEFT))
            reports.append(qual.CaseReport(group, qual.TIER_BLOCK_8X8,
                                           qual.VERDICT_PASS))
            reports.append(qual.CaseReport(group, qual.TIER_PORTABLE,
                                           qual.VERDICT_PASS))
            timings[(group, qual.TIER_BLOCK_8X8)] = 0.85
            timings[(group, qual.TIER_PORTABLE)] = 1.0
        decision = qual.startup_decision(reports, timings,
                                         prefer_shared=False)
        self.assertEqual(decision["layout"], "mixed")


class TestKillSwitchAndReport(unittest.TestCase):
    def test_kill_switch(self):
        self.assertFalse(qual.qualification_kill_switch({}))
        self.assertTrue(qual.qualification_kill_switch(
            {"MLX_OMARCHY_NO_TILE_QUALIFICATION": "1"}))

    def test_report_always_redacts_host(self):
        payload = qual.report({0: qual.TIER_NATIVE}, [], "M1-max", "27.2")
        self.assertEqual(payload["host"], "<redacted>")
        self.assertEqual(payload["gpu"], "M1-max")
        self.assertEqual(payload["groups"], {"0": qual.TIER_NATIVE})
        self.assertEqual(payload["contract"], qual.CONTRACT_VERSION)

    def test_report_carries_case_detail(self):
        case = qual.CaseReport(1, qual.TIER_BLOCK_8X8, qual.VERDICT_PASS,
                               12.5, None)
        payload = qual.report({1: qual.TIER_BLOCK_8X8}, [case])
        self.assertEqual(payload["cases"],
                         [{"group": 1, "tier": qual.TIER_BLOCK_8X8,
                           "verdict": qual.VERDICT_PASS, "us": 12.5}])


if __name__ == "__main__":
    unittest.main()
