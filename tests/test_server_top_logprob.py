"""Parity and dispatch tests against the actual packaged server function."""

import struct
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

import pytest

from scripts.bench_server_top_logprob import (
    PATCH,
    VERSION,
    Tokens,
    apply_patch,
    load_formatter,
    wheel_source,
)

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def formatters():
    mx = pytest.importorskip("mlx.core")
    np = pytest.importorskip("numpy")
    try:
        installed = version("mlx-lm")
    except PackageNotFoundError:
        installed = None
    if installed != VERSION:
        pytest.skip(f"needs the mlx-lm {VERSION} wheel")
    source = wheel_source()
    patched = apply_patch(source, (ROOT / PATCH).read_bytes())
    return mx, load_formatter(source, mx, np), load_formatter(patched, mx, np)


@pytest.fixture
def cpu_formatters(formatters):
    mx, _, _ = formatters
    previous = mx.default_device()
    mx.set_default_device(mx.cpu)
    try:
        yield formatters
    finally:
        mx.set_default_device(previous)


@pytest.mark.parametrize("dtype", ["float32", "float16", "bfloat16"])
def test_top1_unique_skips_partition_and_returns_same_bits(cpu_formatters, monkeypatch, dtype):
    mx, original, candidate = cpu_formatters
    tok = Tokens(12)
    row = mx.array([-8, -9, -float("inf"), -9, -0.0, -9, -14, -9], dtype=getattr(mx, dtype))
    # A lazy strided row with a negative-zero winner is still read exactly.
    expected = original(row[::2], 1, tok)
    assert expected[0]["id"] == 2
    monkeypatch.setattr(mx, "argpartition", lambda *_a, **_k: pytest.fail("full vocab partition"))
    actual = candidate(row[::2], 1, tok)
    assert actual == expected
    assert struct.pack("=d", actual[0]["logprob"]) == struct.pack("=d", -0.0)


def test_top1_ties_and_other_counts_use_original_order(cpu_formatters, monkeypatch):
    mx, original, candidate = cpu_formatters
    tok = Tokens(8)
    rows = [mx.array([-8.0, -0.5, -3.0, -0.5, -float("inf")]),
            mx.full((8,), -float("inf")), mx.array([-8.0, -0.5, -3.0])]
    cases = [(rows[0], 1), (rows[1], 1), (rows[2], 2), (rows[2], 0)]
    expected = [original(row, n, tok) for row, n in cases]
    calls = []
    partition = mx.argpartition

    def record(*args, **kwargs):
        calls.append(kwargs["kth"])
        return partition(*args, **kwargs)

    monkeypatch.setattr(mx, "argpartition", record)
    assert [candidate(row, n, tok) for row, n in cases] == expected
    assert calls == [0, 0, 1]


def test_top1_non_cpu_dispatch_retains_original_formatter(cpu_formatters, monkeypatch):
    mx, original, candidate = cpu_formatters
    tok = Tokens(3)
    row = mx.array([-4.0, -2.0, -3.0])
    mx.eval(row)
    expected = original(row, 1, tok)
    calls = []
    partition = mx.argpartition

    def record(*args, **kwargs):
        calls.append(kwargs["kth"])
        return partition(*args, **kwargs)

    # Intercept the Python dispatch check; keep execution on the CPU fixture.
    monkeypatch.setattr(mx, "default_device", lambda: mx.gpu)
    monkeypatch.setattr(mx, "argpartition", record)
    assert candidate(row, 1, tok) == expected
    assert calls == [0]
