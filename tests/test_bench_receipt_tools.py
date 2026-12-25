"""The chat-model bench receipt tools: aggregate.row's cell contract, and the
details / scan_degenerate receipts, without mlx.

aggregate.py promises "a missing value prints as the reason it is missing,
never as a number" - these tests hold it to that, including partial perf
dicts (which used to print None cells and crash on a ttft block with only
one of median/max). details.py and scan_degenerate.py run as subprocesses:
they read argv at import time, like their callers use them.
"""
import importlib.util
import json
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
spec = importlib.util.spec_from_file_location("bench_aggregate", REPO / "scripts" / "bench" / "aggregate.py")
agg = importlib.util.module_from_spec(spec)
spec.loader.exec_module(agg)


def receipt(**over):
    d = {
        "label": "m9", "turns": [{"load_s": 9.5, "page_cache": "cold"},
                                 {"load_s": 3.0, "page_cache": "warm"},
                                 {"load_s": 2.5, "page_cache": "warm"}],
        "perf": {"prefill_512_tok_s": 1234.5, "prefill_2048_tok_s": 400.5,
                 "decode_after_512_tok_s": {"median": 41.25},
                 "ttft_card_prompt_s": {"median": 0.123, "max": 0.5},
                 "peak_mem_gb_mx": 6.25},
        "cards": {str(i): {"expect": "card", "category": "chart", "full_schema": 1, "outcome": "valid-card",
                           "tokens": 210, "truncated": False} for i in range(6)},
        "gsm": {"q1": {"pass": True, "truncated": False}, "q2": {"pass": False, "truncated": True}},
        "ife": {"i1": {"pass": True, "truncated": False}},
    }
    d.update(over)
    return d


def write(tmp_path, d, name="run.json"):
    path = tmp_path / name
    path.write_text(json.dumps(d))
    return str(path)


def test_num_formats_numbers_and_passes_everything_else_through():
    assert agg.num(3) == "3.00" and agg.num(41.256) == "41.26"
    assert agg.num(None) is None and agg.num("n/a") == "n/a"


def test_nan_bool_and_infinity_print_the_reason_never_a_number():
    # json.dumps writes NaN/Infinity literals into run files when a harness
    # divides by zero, and json true decodes as a bool; the table contract
    # says a value that is not a real measurement prints as a reason.
    assert agg.num(float("nan")) == "not measured"
    assert agg.num(float("inf")) == "not measured"
    assert agg.num(True) == "not measured"
    r = receipt(perf={"prefill_512_tok_s": float("nan"),
                      "prefill_2048_tok_s": True,
                      "decode_after_512_tok_s": {"median": float("nan")},
                      "ttft_card_prompt_s": {"median": float("nan"), "max": 0.5},
                      "peak_mem_gb_mx": 6.25},
                turns=[{"load_s": float("nan"), "page_cache": "cold"},
                       {"load_s": float("inf"), "page_cache": "warm"},
                       {"load_s": 2.5, "page_cache": "warm"}])
    cells = agg.row(write(_tmp(), r))
    assert cells[1] == "not measured"          # cold load was NaN
    assert cells[2] == "2.50"                  # the inf warm turn is skipped
    assert cells[3] == "not measured" and cells[4] == "not measured"
    assert cells[5] == "not measured"          # decode median was NaN
    assert cells[6] == "not measured"          # ttft median was NaN (max real)
    assert cells[7] == "6.25"                  # untouched cells stay numbers


def _tmp():
    import tempfile
    return Path(tempfile.mkdtemp())


def test_a_full_receipt_renders_every_cell(tmp_path):
    cells = agg.row(write(tmp_path, receipt()))
    assert len(cells) == 13
    assert cells[0] == "m9"
    assert cells[1] == "9.50"          # the cold load
    assert cells[2] == "2.50"          # min of the warm restarts
    assert cells[3] == "1234" and cells[4] == "400"   # prefill, {:.0f} (half-even)
    assert cells[5] == "41.2"          # decode median, {:.1f}
    assert cells[6] == "0.12 / 0.50"   # ttft p50 / max
    assert cells[7] == "6.25"          # peak GB
    assert cells[8] == "6/6 (+0 md)"
    assert cells[9] == "0/0"
    assert cells[10] == "1/2" and cells[11] == "1/1"
    assert cells[12] == "1"            # the one truncated gsm reply


def test_a_load_error_row_says_so_and_fills_the_rest_with_blanks(tmp_path):
    err = "x" * 300
    cells = agg.row(write(tmp_path, receipt(turns=[{"load_error": err}])))
    assert len(cells) == 13
    assert cells[1] == f"load failed: {err[:120]}"
    assert cells[2:] == [""] * 11


def test_only_cold_turns_decide_the_cold_cell_and_first_cold_wins(tmp_path):
    turns = [{"load_s": 5.0, "page_cache": "warm"},
             {"load_s": 11.0, "page_cache": "cold (first boot)"},
             {"load_s": 12.0, "page_cache": "cold"}]
    assert agg.row(write(tmp_path, receipt(turns=turns)))[1] == "11.00"


def test_missing_sections_say_not_measured_or_not_run(tmp_path):
    d = receipt(perf=None)
    del d["cards"]; del d["gsm"]; del d["ife"]
    cells = agg.row(write(tmp_path, d))
    assert cells[3:8] == ["not measured"] * 5
    assert cells[8] == "not run" and cells[9] == "not run"
    assert cells[10] == "not run" and cells[11] == "not run"
    assert cells[12] == "0"


def test_a_partial_perf_dict_prints_reasons_never_none_or_crashes(tmp_path):
    # Used to print "None" cells and raise KeyError on a ttft with only median.
    d = receipt(perf={"decode_after_512_tok_s": None,
                      "ttft_card_prompt_s": {"median": 0.1}})
    cells = agg.row(write(tmp_path, d))
    assert cells[3] == "not measured" and cells[4] == "not measured"
    assert cells[5] == "not measured"          # decode null
    assert cells[6] == "not measured"          # ttft without max
    assert cells[7] == "not measured"          # peak missing


def test_card_tallies_count_md_promotable_only_outside_valid(tmp_path):
    cards = {
        "0": {"expect": "card", "outcome": "valid-card", "truncated": False},
        "1": {"expect": "card", "outcome": "shape-ok", "promotable": True, "truncated": False},
        "2": {"expect": "card", "outcome": "refused", "truncated": True},
        "3": {"expect": "prose", "outcome": "prose-only", "truncated": False},
    }
    cells = agg.row(write(tmp_path, receipt(cards=cards)))
    assert cells[8] == "1/3 (+1 md)"
    assert cells[9] == "1/1"
    assert cells[12] == "2"   # the refused card and the truncated gsm reply


def test_partial_turn_entries_print_reasons_never_crash(tmp_path):
    # A turn missing page_cache or with a non-numeric load_s cannot classify
    # cold/warm; the contract still says "not measured", not a KeyError.
    d = receipt(turns=[{"load_s": 5.0},
                     {"load_s": 1.0, "page_cache": None},
                     {"load_s": "9", "page_cache": "cold"},
                     "not-a-turn",
                     {"load_s": 4.0, "page_cache": "warm: second boot"}])
    cells = agg.row(write(tmp_path, d))
    assert cells[1] == "not measured"      # no numeric cold load
    assert cells[2] == "4.00"              # the one usable warm restart


def test_non_dict_sections_and_entries_degrade_to_reasons(tmp_path):
    d = receipt(perf="broken", cards={"0": "not-a-card", "1": {"expect": "card"}},
                gsm={"q1": "not-a-result", "q2": {"truncated": True}}, ife=[1, 2])
    cells = agg.row(write(tmp_path, d))
    assert cells[3:8] == ["not measured"] * 5
    assert cells[8] == "0/1 (+0 md)" and cells[9] == "0/0"
    assert cells[10] == "0/2" and cells[11] == "not run"
    assert cells[12] == "1"


def test_nonstring_load_error_and_missing_label_still_render(tmp_path):
    cells = agg.row(write(tmp_path, receipt(label=None, turns=[{"load_error": {"e": "boom"}}])))
    assert cells[0] == "unlabeled"
    assert cells[1].startswith("load failed: ")
    d = receipt(turns=42, cards=None, label=None)
    cells = agg.row(write(tmp_path, d))
    assert cells[0] == "unlabeled" and cells[1] == "not measured" and cells[8] == "not run"


def test_details_skips_malformed_entries_and_names_missing_label(tmp_path):
    script = REPO / "scripts" / "bench" / "details.py"
    d = {"cards": {"x1": {"expect": "card", "category": "chart", "full_schema": 1,
                          "outcome": "valid-card", "tokens": 5, "truncated": False},
                   "2": "not-a-card"},
         "gsm": {"q1": "not-a-result", "q2": {"pass": True, "truncated": True}}}
    out = subprocess.run([sys.executable, str(script), write(tmp_path, d)],
                         capture_output=True, text=True, check=True).stdout
    assert out.startswith("## ?")
    assert "card 2: not a card entry" in out
    assert "gsm: pass 1/2 fails=['q1'] cap_hits=['q2']" in out


def test_scan_degenerate_tolerates_missing_label_and_partial_entries(tmp_path):
    script = REPO / "scripts" / "bench" / "scan_degenerate.py"
    d = {"cards": {"0": {"text": None}, "1": {"text": "ok !!!!!!!!!!!!!!!! x"}, "2": "bad"},
         "gsm": [1]}
    out = subprocess.run([sys.executable, str(script), write(tmp_path, d)],
                         capture_output=True, text=True, check=True).stdout.strip()
    assert out == "?: degenerate 1/3 cards1@3"


def test_details_sorts_cards_numerically_and_truncates_the_extra(tmp_path):
    script = REPO / "scripts" / "bench" / "details.py"
    d = receipt(cards={
        "10": {"expect": "card", "category": "chart", "full_schema": 1, "outcome": "valid-card",
               "tokens": 210, "truncated": False, "types": "types " * 12},
        "2": {"expect": "prose", "category": "essay", "full_schema": 0, "outcome": "prose-only",
              "tokens": 180, "truncated": False, "promotable": "maybe"},
    })
    out = subprocess.run([sys.executable, str(script), write(tmp_path, d)],
                         capture_output=True, text=True, check=True).stdout
    assert out.index("card  2") < out.index("card 10")   # numeric, not "10" < "2"
    assert "types types types types types "[:40] in out or "types types" in out
    assert "cap=0" in out and "full=1" in out and "full=0" in out


def test_details_reports_phase_passes_and_cap_hits(tmp_path):
    script = REPO / "scripts" / "bench" / "details.py"
    d = receipt(gsm={"q1": {"pass": True, "truncated": False},
                     "q2": {"pass": False, "truncated": True}})
    out = subprocess.run([sys.executable, str(script), write(tmp_path, d)],
                         capture_output=True, text=True, check=True).stdout
    assert "gsm: pass 1/2 fails=['q2'] cap_hits=['q2']" in out


def test_scan_degenerate_marks_each_hit_with_its_phase_and_offset(tmp_path):
    script = REPO / "scripts" / "bench" / "scan_degenerate.py"
    d = receipt(
        cards={"0": {"text": "fine"}, "1": {"text": "prefix !!!!!!!!!!!!!!!! boom"}},
        gsm={"q1": {"text": "!! a short burst is fine"}},
    )
    out = subprocess.run([sys.executable, str(script), write(tmp_path, d)],
                         capture_output=True, text=True, check=True).stdout.strip()
    assert out == "m9: degenerate 1/4 cards1@7"


def test_scan_degenerate_reports_a_clean_receipt(tmp_path):
    script = REPO / "scripts" / "bench" / "scan_degenerate.py"
    d = receipt(cards={"0": {"text": "fine"}})
    out = subprocess.run([sys.executable, str(script), write(tmp_path, d)],
                         capture_output=True, text=True, check=True).stdout.strip()
    assert out == "m9: degenerate 0/4"


# chat_model_bench.perf_phase: after #2824 refused degenerate perf args and
# stopped pricing zero-window decodes, one crash survived -- a prefill median
# of 0 (every rep's first token inside one monotonic clock tick) still fed
# tokens/median and ZeroDivisionErrored while writing the receipt. These hold
# the writer to the "not measured" contract on a flat clock.

spec = importlib.util.spec_from_file_location(
    "chat_model_bench", REPO / "scripts" / "bench" / "chat_model_bench.py")
cmb = importlib.util.module_from_spec(spec)
spec.loader.exec_module(cmb)


class _FakeMx:
    def get_peak_memory(self):
        return 8e9

    def get_cache_memory(self):
        return 1e9

    def get_active_memory(self):
        return 7e9


class _FakeTok:
    def encode(self, text, add_special_tokens=True):
        return [1] * 20


class _FakeBench:
    """run() yields `n` one-token steps 5ms apart (flat=True: all at t=0)."""

    def __init__(self, flat=False):
        self.mx, self.tok = _FakeMx(), _FakeTok()
        self.min_mem_avail = 10**9
        self._flat = flat

    def encode_chat(self, system, user):
        return [1, 2, 3]

    def run(self, tokens, max_tokens, stop_on_eos=True):
        n = max(0, max_tokens)
        times = [0.0] * n if self._flat else [0.005 * (i + 1) for i in range(n)]
        return list(range(n)), times, False


class _Args:
    perf_n = 5
    prefill2048_n = 5
    n_decode = 8


def test_a_frozen_clock_reports_not_measured_instead_of_dividing_by_zero():
    # Every sample at t=0: prefill median 0, decode windows 0. Was:
    # 512 / statistics.median([0.0]*5) -> ZeroDivisionError after the run.
    perf = cmb.perf_phase(_FakeBench(flat=True), _Args())
    assert perf["prefill_512_s"]["median"] == 0.0          # duration cells still report
    assert perf["prefill_512_tok_s"] == "not measured"
    assert perf["prefill_2048_tok_s"] == "not measured"    # prefill2048_n > 0, but unpriceable
    assert perf["decode_after_512_tok_s"] is None


def test_prefill2048_n_zero_still_reports_skipped():
    args = _Args()
    args.prefill2048_n = 0
    perf = cmb.perf_phase(_FakeBench(), args)
    assert perf["prefill_2048_tok_s"] == "skipped (--prefill2048-n 0)"
    assert perf["prefill_512_tok_s"] == 102400.0           # healthy path passes through
