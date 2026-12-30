"""chat_model_bench's perf phase and its numeric arguments.

The decode rate divides by (t_last - t_first): a one-token or empty run and
two samples inside one clock tick are not rates, and a zero --perf-n left
statistics.median([]) to crash. These pin the refusals and the
"not measured" outcomes without mlx or a model.
"""
import importlib.util
import sys
import types
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parent.parent
spec = importlib.util.spec_from_file_location(
    "chat_model_bench", REPO / "scripts" / "bench" / "chat_model_bench.py")
cmb = importlib.util.module_from_spec(spec)
spec.loader.exec_module(cmb)


class _Mx:
    @staticmethod
    def get_peak_memory():
        return 0

    get_cache_memory = get_active_memory = get_peak_memory


class _Tok:
    @staticmethod
    def encode(text):
        return [1, 2, 3, 4]


class _Bench:
    """Runs returning the queued times, left to right; a single times list
    is the answer to every call."""

    def __init__(self, runs):
        self._runs = [list(r) for r in runs]
        self.mx = _Mx()
        self.tok = _Tok()
        self.min_mem_avail = 0

    def encode_chat(self, system, user):
        return [0, 1, 2]

    def run(self, tokens, max_tokens, stop_on_eos=True):
        times = self._runs[0] if len(self._runs) == 1 else self._runs.pop(0)
        return [], list(times), False


def _perf(bench, perf_n=2, prefill2048_n=0, n_decode=3):
    args = types.SimpleNamespace(perf_n=perf_n, prefill2048_n=prefill2048_n,
                                 n_decode=n_decode)
    return cmb.perf_phase(bench, args)


def test_decode_rate_and_prefill_record_when_runs_are_healthy():
    perf = _perf(_Bench([[0.1, 0.2, 0.3]]))
    assert perf["decode_after_512_tok_s"]["median"] == pytest.approx(10.0)
    assert perf["prefill_512_s"]["median"] == 0.1
    assert perf["prefill_512_tok_s"] == 5120.0
    assert perf["ttft_card_prompt_s"]["median"] == 0.1
    assert perf["prefill_2048_tok_s"] == "skipped (--prefill2048-n 0)"


def test_one_token_runs_have_no_decode_window():
    # (len(times) - 1) / (times[-1] - times[0]) was 0 / 0.0 here.
    perf = _perf(_Bench([[0.5]]))
    assert perf["decode_after_512_tok_s"] is None
    assert perf["prefill_512_s"]["median"] == 0.5


def test_samples_inside_one_clock_tick_are_not_a_rate():
    # monotonic() can return the same value twice on a coarse clock.
    perf = _perf(_Bench([[1.0, 1.0]]))
    assert perf["decode_after_512_tok_s"] is None
    assert perf["prefill_512_s"]["median"] == 1.0


def test_runs_that_yield_nothing_report_not_measured():
    perf = _perf(_Bench([[]]))
    assert perf["prefill_512_s"] is None
    assert perf["prefill_512_tok_s"] == "not measured"
    assert perf["decode_after_512_tok_s"] is None
    assert perf["ttft_card_prompt_s"] is None


def test_healthy_prefill_with_a_dropped_decode_sample():
    # One zero-window sample among good ones: the rest still count.
    perf = _perf(_Bench([[0.1, 0.2, 0.3], [0.1, 0.2, 0.3],  # ttft warmups
                         [0.1, 0.2, 0.3], [0.1, 0.2, 0.3],  # ttft
                         [0.1, 0.2, 0.3],                   # 512 warmup
                         [0.5, 0.6, 0.7], [0.5, 0.5]]))     # p512 reps
    assert perf["prefill_512_s"]["n"] == 2
    assert perf["decode_after_512_tok_s"]["n"] == 1
    assert perf["decode_after_512_tok_s"]["median"] == pytest.approx(10.0)


def _argv(*extra):
    return ["chat_model_bench", "--model-id", "m/m", "--revision", "abc",
            "--model-label", "m", "--out", "/tmp/x.json", *extra]


@pytest.mark.parametrize("flag,value", [
    ("--max-tokens", "0"), ("--max-tokens", "-2"),
    ("--n-decode", "1"), ("--n-decode", "0"), ("--n-decode", "-4"),
    ("--perf-n", "0"), ("--prefill2048-n", "-1"),
])
def test_numeric_args_below_their_floor_refuse(monkeypatch, flag, value):
    monkeypatch.setattr(sys, "argv", _argv(flag, value))
    with pytest.raises(SystemExit) as caught:
        cmb.main()
    assert caught.value.code == 2
