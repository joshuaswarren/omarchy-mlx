#!/usr/bin/env python3
# Copyright © 2026 Joshua Warren / mlx-omarchy contributors.
# SPDX-License-Identifier: MIT
"""Tests for tools/serve-bench/serve_bench.py chat_stream().

decode_tok_s divides (completion_tokens - 1) by the decode window
(wall - ttft). The wall must be the raw clock value — the rounded print
value can sit BELOW the unrounded ttft, yielding a negative or
one-clock-tick window and a signed/inflated rate; a one-token
completion has no window at all. All of those are "not measured".
"""

import json
import sys
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).parent / "serve-bench"))

import serve_bench as sb  # noqa: E402


class _Resp:
    """Minimal file-like for urllib.request.urlopen's return."""

    def __init__(self, lines):
        self._lines = lines

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False

    def __iter__(self):
        return iter(self._lines)


_CHUNK = {"choices": [{"delta": {"content": "x"}}]}


def _sse(events, usage):
    lines = [b"data: " + json.dumps(e).encode() + b"\n" for e in events]
    if usage is not None:
        lines.append(b"data: " + json.dumps({"usage": usage}).encode() + b"\n")
    lines.append(sb.SSE_DONE + b"\n")
    return lines


def _drive(monkeypatch, times, lines):
    """Run chat_stream with a scripted clock and canned SSE lines."""
    clock = iter(times)
    monkeypatch.setattr(sb, "time",
                        SimpleNamespace(time=lambda: next(clock)))
    monkeypatch.setattr(sb, "urllib", SimpleNamespace(request=SimpleNamespace(
        Request=lambda *a, **k: object(),
        urlopen=lambda *a, **k: _Resp(lines))))
    return sb.chat_stream(8081, {"model": "m", "messages": []}, 30)


def test_decode_tok_s_subtracts_unrounded_wall(monkeypatch):
    # The clock starts at 0.0009: ttft = 0.049 s, raw wall = 0.0535 s,
    # window = 0.0045 s. Subtracting the rounded wall (0.053) instead
    # would give a 0.004 s window (1000 tok/s), not 888.89.
    res = _drive(monkeypatch, [0.0009, 0.0499, 0.0544],
                 _sse([_CHUNK], {"completion_tokens": 5, "prompt_tokens": 7}))
    assert res["decode_tok_s"] == round(4 / 0.0045, 2)
    assert res["wall_s"] == 0.053
    assert res["ttft_s"] == 0.049


def test_decode_tok_s_nonpositive_window_is_none(monkeypatch):
    # A window at/under zero (clock skew, or rounded wall below ttft)
    # is not a rate.
    res = _drive(monkeypatch, [10.0, 10.5, 10.4],
                 _sse([_CHUNK], {"completion_tokens": 5}))
    assert res["decode_tok_s"] is None


def test_decode_tok_s_single_token_is_none(monkeypatch):
    # One generated token has no decode window.
    res = _drive(monkeypatch, [1.0, 1.05, 1.10],
                 _sse([_CHUNK], {"completion_tokens": 1}))
    assert res["decode_tok_s"] is None


def test_decode_tok_s_missing_usage_is_none(monkeypatch):
    res = _drive(monkeypatch, [1.0, 1.05, 1.10], _sse([_CHUNK], None))
    assert res["decode_tok_s"] is None
    assert res["completion_tokens"] is None


def test_decode_tok_s_normal_window(monkeypatch):
    res = _drive(monkeypatch, [0.0, 0.05, 0.15],
                 _sse([_CHUNK, _CHUNK], {"completion_tokens": 11}))
    assert res["decode_tok_s"] == 100.0
    assert res["ttft_s"] == 0.05
    assert res["wall_s"] == 0.15
