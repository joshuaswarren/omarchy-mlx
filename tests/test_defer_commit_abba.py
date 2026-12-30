"""The ABBA runner's pure helpers: plans, parses and summaries at their edges (light CPU only).

scripts/defer_commit_abba.py is stdlib-only, so these run anywhere; nothing here needs
mlx, a GPU or a C++ build.
"""
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import defer_commit_abba as d


def leg(arm, tps, digest="abc", provenance="p1 lib=sha256:00"):
    return (arm, {"decode_tps": tps, "ids_sha256_16": digest,
                  "env_value": "0" if arm == "A" else "1",
                  "provenance": provenance})


def test_leg_plan_is_abba_and_zero_cycles_plan_nothing():
    assert d.leg_plan(1) == ["A", "B", "B", "A"]
    plan = d.leg_plan(3)
    assert len(plan) == 12 and plan[0] == "A" and plan[-1] == "A"
    assert [plan[i * 4:(i + 1) * 4] for i in range(3)] == [["A", "B", "B", "A"]] * 3
    assert d.leg_plan(0) == []


def test_parse_leg_takes_the_last_bench_row_and_tolerates_missing_provenance():
    row = d.parse_leg('provenance: p1 lib=sha256:00\n'
                      '{"decode_tps": 1.0, "engine": "bench_decode"}\n'
                      '{"decode_tps": 2.5, "engine": "bench_decode"}\n')
    assert row["decode_tps"] == 2.5 and row["provenance"] == "p1 lib=sha256:00"
    row = d.parse_leg('{"decode_tps": 3.0, "engine": "bench_decode"}\nnoise\n')
    assert row["decode_tps"] == 3.0 and row["provenance"] is None


def test_parse_leg_without_a_bench_row_raises_value_error():
    with pytest.raises(ValueError, match="no bench_decode result line"):
        d.parse_leg("provenance: only\nand noise\n")
    with pytest.raises(ValueError):
        d.parse_leg("")


def row(tps, digest, provenance="p1"):
    return {"decode_tps": tps, "ids_sha256_16": digest, "provenance": provenance}


def test_summarize_of_no_legs_is_coherent_and_names_no_speedup():
    s = d.summarize([])
    assert s["digests"] == [] and s["identical"] is False
    assert s["provenance"] is None and s["provenance_mixed"] is True
    assert s["arms"] == {} and s["speedup"] is None


def test_summarize_medians_identical_digests_and_speedup():
    legs = [leg("A", 38.0), leg("B", 40.1), leg("B", 39.9), leg("A", 38.2)]
    s = d.summarize(legs)
    assert s["identical"] is True and s["digests"] == ["abc"]
    assert s["provenance_mixed"] is False and s["provenance"] == "p1 lib=sha256:00"
    assert s["arms"]["A"]["median_decode_tps"] == round((38.0 + 38.2) / 2, 4)
    assert s["arms"]["B"]["median_decode_tps"] == 40.0
    assert s["speedup"] == round(40.0 / 38.1, 4)


def test_summarize_flags_mixed_provenance_and_mixed_digests():
    legs = [leg("A", 38.0, digest="abc", provenance="p1"),
            leg("B", 40.0, digest="xyz", provenance="p2 lib=sha256:01")]
    s = d.summarize(legs)
    assert s["identical"] is False and s["digests"] == ["abc", "xyz"]
    assert s["provenance"] is None and s["provenance_mixed"] is True


def test_summarize_speedup_stays_none_for_a_missing_or_zero_arm():
    one_arm = d.summarize([leg("A", 38.0), leg("A", 38.2)])
    assert one_arm["speedup"] is None
    zero = d.summarize([leg("A", 0.0), leg("B", 40.0)])
    assert zero["speedup"] is None  # a zero median must not divide, not crash


def test_print_table_survives_an_empty_summary_and_prints_the_verdict(capsys):
    d.print_table([], d.summarize([]), "MLX_OMARCHY_X")
    out = capsys.readouterr().out
    assert "ids identical: False" in out and "speedup" not in out
    legs = [leg("A", 38.0), leg("B", 40.0)]
    d.print_table(legs, d.summarize(legs), "MLX_OMARCHY_X")
    out = capsys.readouterr().out
    assert "leg 0: A (MLX_OMARCHY_X=0)" in out and "speedup 1.053x (B/A)" in out
