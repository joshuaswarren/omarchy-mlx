# SPDX-License-Identifier: Apache-2.0
"""ASD benchmark/policy guard (WB #374): the graphed-baseline contract.

OmegaLoop's Aggressive Speculative Decoding gates drafting on a depth-1
shallow check and verifies at the target loop depth. The guard's own rule
refuses to credit any ASD ratio whose baseline arm was not graphed, and
checks every reported round against the contract the receipt declares.
Pure Python: no mlx import, no GPU.
"""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from omarchy_mlx import asd_guard as g


def cfg(**kw):
    return g.AsdConfig(target_depth=kw.pop("target_depth", 48), **kw)


def receipt(**over):
    doc = {
        "schema": g.SCHEMA,
        "engine": "bench",
        "config": {"target_depth": 48, "shallow_depth": 1,
                   "block_tokens": 12, "extend_threshold": 4, "max_blocks": 4},
        "baseline": {"graphed": True, "tok_per_s": 120.0},
        "asd": {"graphed": True, "tok_per_s": 300.0},
        "rounds": [{"shallow_matches": [12, 8, 2], "accepted": 30}],
    }
    doc.update(over)
    return doc


def kinds(report):
    return [f["kind"] for f in report["findings"]]


class TestConfig:
    def test_paper_defaults(self):
        c = cfg()
        assert (c.shallow_depth, c.block_tokens, c.extend_threshold, c.max_blocks) == (1, 12, 4, 4)

    def test_shallow_must_stay_below_target(self):
        for d in (48, 49):
            with pytest.raises(ValueError, match="shallower"):
                cfg(shallow_depth=d)

    def test_threshold_cannot_exceed_a_block(self):
        with pytest.raises(ValueError, match="exceeds"):
            cfg(extend_threshold=13)

    def test_fields_are_whole_positive_ints(self):
        for name in ("target_depth", "shallow_depth", "block_tokens", "extend_threshold", "max_blocks"):
            for bad in (0, -1, 1.5, True, "4"):
                with pytest.raises(ValueError, match=name):
                    cfg(**{name: bad})


class TestDraftBlocks:
    def test_streak_of_matching_blocks_caps_at_n_max(self):
        c = cfg()
        assert g.draft_blocks(c, [12, 12, 12, 12, 12]) == 4
        assert g.draft_blocks(c, [12, 12, 12]) == 4

    def test_a_check_under_eta_stops_drafting(self):
        c = cfg()
        assert g.draft_blocks(c, [12, 3, 12]) == 2
        assert g.draft_blocks(c, [2]) == 1
        assert g.draft_blocks(c, []) == 1

    def test_boundary_at_eta_continues(self):
        assert g.draft_blocks(cfg(), [4, 4, 4]) == 4


class TestRoundAccounting:
    def test_counts(self):
        acc = g.round_accounting(cfg(), 3)
        assert acc == {"draft_forwards": 3, "shallow_forwards": 3, "deep_forwards": 1,
                       "drafted_tokens": 36, "max_accepted": 37}

    def test_blocks_outside_one_to_n_max_are_refused(self):
        for n in (0, 5, 1.5, True):
            with pytest.raises(ValueError):
                g.round_accounting(cfg(), n)


class TestCheck:
    def test_a_clean_receipt_credits_its_speedup(self):
        report = g.check(receipt())
        assert report["ok"]
        assert report["speedup"] == pytest.approx(2.5)
        assert report["findings"] == []

    def test_the_ungraphed_baseline_trap_is_refused(self):
        # A ratio against a baseline that never captured its forward path
        # folds dispatch overhead into the baseline's per-token time: not
        # a speedup, whatever the measured ratio says.
        report = g.check(receipt(baseline={"graphed": False, "tok_per_s": 60.0},
                                 claimed_speedup=8.0))
        assert not report["ok"]
        assert report["speedup"] is None
        assert "ungraphed-baseline" in kinds(report)
        assert report["measured_ratio"] == pytest.approx(5.0)

    def test_an_undeclared_baseline_graph_state_is_not_a_pass(self):
        report = g.check(receipt(baseline={"tok_per_s": 60.0}))
        assert "ungraphed-baseline" in kinds(report)
        assert report["speedup"] is None

    def test_the_asd_arm_must_be_graphed_too(self):
        report = g.check(receipt(asd={"graphed": False, "tok_per_s": 300.0}))
        assert "ungraphed-asd" in kinds(report)
        assert report["speedup"] is None

    def test_findings_forbid_a_credited_speedup_even_with_graphed_arms(self):
        # ok is false and speedup stays null for every non-arm finding too.
        for over in (
            {"rounds": [{"shallow_matches": [12, 2, 12]}]},
            {"rounds": [{"shallow_matches": [12], "accepted": 99}]},
            {"claimed_speedup": 8.0},
        ):
            report = g.check(receipt(**over))
            assert not report["ok"] and report["speedup"] is None, over

    def test_missing_or_empty_rounds_show_no_contract_evidence(self):
        doc = receipt()
        del doc["rounds"]
        report = g.check(doc)
        assert not report["ok"] and report["speedup"] is None
        report = g.check(receipt(rounds=[]))
        assert "rounds-missing" in kinds(report)
        assert report["speedup"] is None

    def test_a_config_that_is_not_an_object_flags_not_crashes(self):
        for bad in ("text", [1, 2], 4):
            report = g.check(receipt(config=bad))
            assert "config-invalid" in kinds(report)
            assert not report["ok"] and report["speedup"] is None

    def test_a_ratio_past_the_float_range_is_unmeasurable(self):
        report = g.check(receipt(baseline={"graphed": True, "tok_per_s": 1e-300},
                                 asd={"graphed": True, "tok_per_s": 1e300}))
        assert not report["ok"]
        assert "unmeasurable" in kinds(report)
        assert report["speedup"] is None and report["measured_ratio"] is None

    def test_missing_or_unmeasurable_arms(self):
        for arm in ({"baseline": None}, {"asd": "fast"}):
            report = g.check(receipt(**arm))
            assert not report["ok"] and report["speedup"] is None

    def test_non_finite_or_nonpositive_rates_are_refused(self):
        for bad in (0, -5.0, float("nan"), float("inf"), "300", 10**400, True):
            report = g.check(receipt(asd={"graphed": True, "tok_per_s": bad}))
            assert "unmeasurable" in kinds(report), bad
            assert report["speedup"] is None

    def test_a_claim_far_off_the_measured_ratio_flags(self):
        report = g.check(receipt(claimed_speedup=8.0))
        assert "inflated-claim" in kinds(report)
        assert report["speedup"] is None
        report = g.check(receipt(claimed_speedup=2.6))
        assert "inflated-claim" not in kinds(report)

    def test_drafting_past_n_max_flags(self):
        report = g.check(receipt(rounds=[{"shallow_matches": [12, 12, 12, 12, 12]}]))
        assert "past-max-blocks" in kinds(report)
        assert report["speedup"] is None

    def test_drafting_after_a_shallow_fail_flags(self):
        report = g.check(receipt(rounds=[{"shallow_matches": [12, 2, 12]}]))
        assert "drafted-past-shallow-fail" in kinds(report)
        assert report["speedup"] is None

    def test_a_failing_last_block_is_fine(self):
        report = g.check(receipt(rounds=[{"shallow_matches": [12, 3]}]))
        assert "drafted-past-shallow-fail" not in kinds(report)
        assert report["speedup"] == pytest.approx(2.5)

    def test_accepting_more_than_drafted_plus_bonus_flags(self):
        report = g.check(receipt(rounds=[{"shallow_matches": [12], "accepted": 14}]))
        assert "impossible-acceptance" in kinds(report)
        assert report["speedup"] is None
        report = g.check(receipt(rounds=[{"shallow_matches": [12], "accepted": 13}]))
        assert "impossible-acceptance" not in kinds(report)
        assert report["speedup"] == pytest.approx(2.5)

    def test_a_malformed_round_entry_flags_not_crashes(self):
        for rnd in (42, {}, {"shallow_matches": "yes"}, {"shallow_matches": [99]}, {"shallow_matches": [1.5]}):
            report = g.check(receipt(rounds=[rnd]))
            assert "round-malformed" in kinds(report), rnd
            assert report["speedup"] is None

    def test_an_invalid_config_flags_and_skips_round_checks(self):
        doc = receipt()
        doc["config"]["shallow_depth"] = 48
        report = g.check(doc)
        assert "config-invalid" in kinds(report)
        assert not report["ok"] and report["speedup"] is None

    def test_wrong_schema_or_non_object_is_refused_by_name(self):
        with pytest.raises(ValueError, match="schema"):
            g.check({"schema": "other"})
        with pytest.raises(ValueError, match="object"):
            g.check([])

    def test_describe_names_the_verdict(self):
        text = g.describe(g.check(receipt()))
        assert "2.5x" in text
        text = g.describe(g.check(receipt(baseline={"graphed": False, "tok_per_s": 60.0})))
        assert "not credited" in text and "ungraphed-baseline" in text
