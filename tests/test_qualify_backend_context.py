"""qualify_backend_context.per_sentence_tokens: the measurement must fail
by name, not by arithmetic.

Both probes ask the server for its own usage.prompt_tokens; when the two
counts come back equal (the server clamped the larger prompt, a stub
answered both the same, or a 200 reply carries no usage block), the rate
is 0 or undefined and every downstream division
(tokens - margin - 80) / per and args.tokens / per crashed the whole
qualifying run mid-receipt. Stdlib-only; post is stubbed.
"""
import importlib.util
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parent.parent
spec = importlib.util.spec_from_file_location(
    "qualify_backend_context", REPO / "scripts" / "qualify_backend_context.py")
qbc = importlib.util.module_from_spec(spec)
spec.loader.exec_module(qbc)


def _stub_post(monkeypatch, replies):
    queue = list(replies)
    monkeypatch.setattr(qbc, "post", lambda url, body, timeout: queue.pop(0))


def _ok(prompt_tokens):
    return 200, {"usage": {"prompt_tokens": prompt_tokens}}, 0.01


def test_rate_is_the_prompt_token_slope(monkeypatch):
    _stub_post(monkeypatch, [_ok(1000), _ok(4000)])
    assert qbc.per_sentence_tokens("http://x") == pytest.approx(20.0)


def test_equal_probe_counts_refuse_instead_of_dividing_by_zero(monkeypatch):
    _stub_post(monkeypatch, [_ok(500), _ok(500)])
    with pytest.raises(RuntimeError, match="did not grow"):
        qbc.per_sentence_tokens("http://x")


def test_shrinking_probe_counts_refuse(monkeypatch):
    _stub_post(monkeypatch, [_ok(900), _ok(300)])
    with pytest.raises(RuntimeError, match="did not grow"):
        qbc.per_sentence_tokens("http://x")


def test_a_200_reply_without_usage_refuses_instead_of_keyerror(monkeypatch):
    _stub_post(monkeypatch, [_ok(500), (200, {"choices": []}, 0.01)])
    with pytest.raises(RuntimeError, match="usage.prompt_tokens"):
        qbc.per_sentence_tokens("http://x")


def test_http_failure_still_refuses_with_status(monkeypatch):
    _stub_post(monkeypatch, [_ok(500), (500, "server error", 0.01)])
    with pytest.raises(RuntimeError, match="HTTP 500"):
        qbc.per_sentence_tokens("http://x")
