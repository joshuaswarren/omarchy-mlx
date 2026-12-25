"""bsched analyze edge cases: partial census cells, torn pair lines, the bar.

The census loader must keep going over a directory that mixes good cells with
malformed JSON, cells without a trace, and cells whose trace_delta carries
only some counters. The A/B loader must skip a torn last line of a live
pairs.jsonl the same way, and the +1.5 percent landing bar must be exactly:
median >= 1.5, ranges disjoint, n >= 5.
"""

import contextlib
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "tools" / "bsched"))

import analyze  # noqa: E402


def cell(label="a", wave=0, depth=64, prefill=448, passes=1, trace=None, **extra):
    d = {
        "label": label,
        "wave": wave,
        "protocol": {"new_tokens": depth, "prefill_tokens": prefill, "passes": passes},
        "trace_delta": trace
        if trace is not None
        else {
            "vk_compute_dispatches": 10,
            "barriers_emitted": 4,
            "barriers_skipped": 1,
            "vk_buffer_copies": 2,
            "vk_buffer_fills": 0,
            "vk_submissions": 3,
        },
        "ordered_records_sha256": "d" * 64,
        "decode_tok_rate": {"median": 100.0},
    }
    d.update(extra)
    return d


class RateTests(unittest.TestCase):
    def test_dict_takes_median_list_takes_mid_of_rates_scalar_passes_through(self):
        self.assertEqual(analyze._rate({"k": {"median": 7}}, "k"), 7)
        rates = [{"pure_prefill_tok_rate": 3}, {"pure_prefill_tok_rate": 1},
                 {"pure_prefill_tok_rate": 2}]
        self.assertEqual(analyze._rate({"k": rates}, "k"), 2)
        self.assertEqual(analyze._rate({"k": []}, "k"), [])
        self.assertIsNone(analyze._rate({}, "k"))
        self.assertEqual(analyze._rate({"k": 5}, "k"), 5)


class LoadCellsTests(unittest.TestCase):
    def test_keeps_good_cells_and_skips_malformed_and_traceless_ones(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            (root / "good.json").write_text(json.dumps(cell()), encoding="utf-8")
            (root / "torn.json").write_text("{not json", encoding="utf-8")
            (root / "notrace.json").write_text(json.dumps({"label": "x"}), encoding="utf-8")
            cells = analyze.load_cells(str(root))
            self.assertEqual([c["label"] for c in cells], ["a"])

    def test_partial_trace_delta_reads_absent_counters_as_none(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            (root / "p.json").write_text(
                json.dumps(cell(trace={"vk_compute_dispatches": 9})), encoding="utf-8"
            )
            (c,) = analyze.load_cells(str(root))
            self.assertEqual(c["dispatches"], 9)
            # absent counters are None, never 0 — 0 is a real count and would
            # quietly bend a per-token slope
            self.assertEqual(
                (c["barriers"], c["skipped"], c["copies"], c["fills"], c["submissions"]),
                (None, None, None, None, None),
            )


def loaded(**kw):
    """A cell as load_cells hands it to per_token: flat keys, counters present."""
    raw = cell(**{k: v for k, v in kw.items() if k not in ("depth", "wave")})
    raw.update(
        depth=kw.get("depth"),
        wave=kw.get("wave"),
        tps=100.0,
        passes=1,
        prefill=448,
        digest="d" * 64,
        dispatches=10,
        barriers=4,
        skipped=1,
        copies=2,
        fills=0,
        submissions=3,
    )
    return raw


class PerTokenTests(unittest.TestCase):
    def test_under_two_cells_or_flat_depths_give_none(self):
        self.assertIsNone(analyze.per_token([], 0))
        self.assertIsNone(analyze.per_token([loaded(depth=64)], 0))
        flat = [loaded(depth=64), loaded(label="b", depth=64)]
        self.assertIsNone(analyze.per_token(flat, 0))
        self.assertIsNone(analyze.per_token([loaded(wave=1, depth=32), loaded(wave=1)], 1))

    def test_slope_uses_extreme_depths_among_decode_cells(self):
        lo = loaded(label="lo", wave=1, depth=32)
        mid = loaded(label="mid", wave=1, depth=64)
        off = loaded(label="off", wave=0, depth=256)  # other wave: ignored
        pt = analyze.per_token([lo, mid, off], 1)
        self.assertIsNotNone(pt)
        self.assertEqual((pt["depth_lo"], pt["depth_hi"], pt["wave"]), (32, 64, 1))
        self.assertEqual(pt["dispatches_per_token"], 0.0)

    def test_slope_omits_a_counter_an_endpoint_did_not_record(self):
        lo = loaded(label="lo", wave=1, depth=32)
        hi = loaded(label="hi", wave=1, depth=64)
        hi.update(dispatches=9, barriers=None)  # a partial cell: barriers never recorded
        pt = analyze.per_token([lo, hi], 1)
        self.assertIsNotNone(pt)
        self.assertNotIn("barriers_per_token", pt)      # no slope, not a wrong one
        self.assertEqual(pt["dispatches_per_token"], round((9 - 10) / 32, 2))


def pair(delta, ctl=100.0, cand=None, depth=512, prefill=448, i=0):
    if cand is None:
        cand = ctl * (1 + delta / 100.0)
    return {
        "depth": depth,
        "prefill": prefill,
        "delta_pct": delta,
        "ctl_tps": ctl,
        "cand_tps": cand,
        "ctl_digest": "c" * 64,
        "cand_digest": "c" * 64,
        "digest": "d" * 64,
        "i": i,
    }


def ab_output(pairs_lines):
    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "pairs.jsonl"
        p.write_text("".join(json.dumps(x) + "\n" for x in pairs_lines), encoding="utf-8")
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            analyze.ab_report(str(p))
        return buf.getvalue()


class AbReportTests(unittest.TestCase):
    def test_torn_last_line_is_skipped_not_fatal(self):
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "pairs.jsonl"
            p.write_text(json.dumps(pair(2.0)) + "\n{torn\n", encoding="utf-8")
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                analyze.ab_report(str(p))
            out = buf.getvalue()
            self.assertIn("n=1", out)
            self.assertIn("skipped 1 torn line", out)  # the skip is said out loud

    def test_a_damaged_line_before_the_last_stays_an_error(self):
        """Only the last line may be torn; a mid-file corruption must not drop a
        pair silently and bend the verdict."""
        bad = pair(-20.0, i=0)
        lines = [json.dumps(bad), "{torn"] + [json.dumps(pair(2.0, i=i)) for i in range(5)]
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "pairs.jsonl"
            p.write_text("\n".join(lines) + "\n", encoding="utf-8")
            with self.assertRaises(json.JSONDecodeError):
                analyze.ab_report(str(p))

    def test_digest_mismatch_inside_a_pair_refuses(self):
        """A pair whose arms produced different records is corrupt data, so it
        is a hard refuse - and an explicit one, since `python -O` strips assert
        statements and would let the pair reach the verdict."""
        bad = pair(2.0)
        bad["cand_digest"] = "x" * 64
        with self.assertRaises(ValueError):
            ab_output([bad])

    def test_pairs_pooling_different_digests_refuse(self):
        """Each pair may be internally consistent while the group mixes two
        different outputs; pooling them into one median is just as invalid as
        a single mismatched pair."""
        a = pair(2.0, i=0)
        b = pair(2.1, i=1)
        b["ctl_digest"] = b["cand_digest"] = "y" * 64
        with self.assertRaises(ValueError):
            ab_output([a, b])

    def test_groups_with_a_uniform_digest_still_pass(self):
        good = [pair(2.0, i=i) for i in range(5)]
        out = ab_output(good)
        self.assertIn("PASS-candidate", out)

    def test_bar_is_at_least_one_point_five_disjoint_and_five_pairs(self):
        at_bar = [pair(1.5, i=i) for i in range(5)]
        self.assertIn("PASS-candidate", ab_output(at_bar))
        under = [pair(1.49, i=i) for i in range(5)]
        out = ab_output(under)
        self.assertIn("below-bar", out)
        self.assertNotIn("PASS-candidate", out)
        short = [pair(9.0, i=i) for i in range(4)]
        out = ab_output(short)
        self.assertIn("below-bar", out)
        self.assertNotIn("PASS-candidate", out)
        # ranges cross: ctl spans 50..170 while each cand sits +9 percent on its ctl
        overlapping = [pair(9.0, ctl=50.0 + 30 * i, i=i) for i in range(5)]
        out = ab_output(overlapping)
        self.assertIn("below-bar", out)
        self.assertNotIn("PASS-candidate", out)

    def test_negative_disjoint_range_also_counts_as_disjoint(self):
        regression = [pair(-9.0, i=i) for i in range(5)]
        out = ab_output(regression)
        self.assertIn("below-bar", out)  # median negative: disjoint but below the bar
        self.assertIn("disjoint=True", out)


if __name__ == "__main__":
    unittest.main()
