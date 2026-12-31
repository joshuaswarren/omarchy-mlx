"""The prompt cache must follow speculative layer replacements on both pins."""

import ast
from contextlib import nullcontext
import functools
import math
import os
import runpy
from types import SimpleNamespace as NS

import pytest

from tests.test_mlxlm_speculative_lookup import site


class Tokens(list):
    size = property(len)

    def __getitem__(self, key):
        if key is None:
            return self
        if isinstance(key, tuple):
            key = key[1]
        part = super().__getitem__(key)
        return Tokens(part) if isinstance(key, slice) else part

    def astype(self, _):
        return self

    squeeze = astype

    def __sub__(self, _):
        return self

    def item(self):
        value, = self
        return value

    def tolist(self):
        return list(self)


class Layer:
    def __init__(self, rows=()):
        self.rows = list(rows)

    offset = property(lambda self: len(self.rows))
    state = property(lambda self: self.rows)

    def is_trimmable(self):
        return True

    def trim(self, n):
        if n:
            del self.rows[-n:]
        return n

    def to_quantized(self, **kwargs):
        return Packed(self.rows)


class Packed(Layer):
    def to_quantized(self, **kwargs):
        return self


class Model:
    def __init__(self, count, token):
        self.layers, self.token = range(count), token

    def __call__(self, ids, cache):
        assert len(cache) == len(self.layers)
        for layer in cache:
            layer.rows.extend(ids)
        return Tokens([self.token] * len(ids))


def noop(*args, **kwargs):
    pass


@pytest.fixture(scope="module")
def decode(site):
    # The installed decoder, quantizer and trim helpers run with scripted
    # rows. No device, tokenizer or weights are needed.
    mx = NS(array=lambda ids, *args: Tokens(ids), uint32=int, stream=nullcontext,
            concatenate=lambda parts, axis=0: Tokens(i for part in parts for i in part),
            logsumexp=noop, eval=noop, async_eval=noop, clear_cache=noop)
    ns = dict(mx=mx, functools=functools, os=os, math=math, generation_stream=None,
              DEFAULT_QUANTIZED_KV_START=0, _omarchy_verify_pass=nullcontext,
              maya=NS(**runpy.run_path(str(site / "omarchy_maya.py"))),
              _TRACKK_KV=False, _SEAL_KV=False, KVCache=Layer, QuantizedKVCache=Packed,
              BatchKVCache=type("Batch", (), {}), BatchQuantizedKVCache=type("BatchQ", (), {}))
    names = {"_BaseCache", "CacheList", "RotatingKVCache", "trim_prompt_cache",
             "can_trim_prompt_cache", "_entry_offset", "_quantize_uniform_entry",
             "_omarchy_dense_rows", "_omarchy_kv_prefill_rows",
             "maybe_quantize_kv_cache", "_SpeculativeCache", "_processor_history",
             "_extend_history", "speculative_generate_step"}
    mod = ast.parse("from __future__ import annotations\n")
    for path in (site / "models/cache.py", site / "generate.py"):
        for node in ast.parse(path.read_text()).body:
            name = getattr(node, "name", "")
            if name in names or name.startswith("_omarchy_spec_"):
                mod.body.append(node)
    exec(compile(mod, str(site / "generate.py"), "exec"), ns)
    ns["cache"] = NS(**ns)
    return ns["speculative_generate_step"]


@pytest.mark.parametrize("start", [0, 99])
@pytest.mark.parametrize("stop", [False, True])
def test_accepted_draft_advances_quantized_cache_one_row_at_a_time(
        decode, monkeypatch, start, stop):
    monkeypatch.setenv("MLX_OMARCHY_SPEC_ADAPT", "0")
    monkeypatch.setenv("MLX_OMARCHY_SDPA_SPLIT_ROWS", "1")
    calls = []

    class Draft(Model):
        def __call__(self, ids, cache):
            calls.append((cache[0].offset, list(ids)))
            return super().__call__(ids, cache)

    prompt = Tokens([1, 2, 3, 4])
    layers = [Layer(), Layer()]
    steps = decode(prompt, Model(1, 9), Draft(1, 9), prompt_cache=layers, kv_bits=8,
                   num_draft_tokens=3, quantized_kv_start=start, prefill_step_size=1,
                   sampler=lambda scores: scores, max_tokens=10)
    try:
        ids = [next(steps)[0] for _ in range(6)] if stop else [x[0] for x in steps]
    finally:
        steps.close()
    assert ids == [9] * (6 if stop else 10)
    assert all(len(rows) == 1 for _, rows in calls)
    assert [pos for pos, _ in calls] == list(range(len(calls)))
    for layer in layers:
        assert layer.rows == (prompt + ids)[:layer.offset]
        assert len(prompt) + len(ids) - 2 <= layer.offset <= len(prompt) + len(ids)


@pytest.mark.parametrize("start", [0, 5, 7, 99])
@pytest.mark.parametrize("stop", [False, True])
def test_rejected_ids_never_replace_the_accepted_prefix(decode, monkeypatch, start, stop):
    monkeypatch.setenv("MLX_OMARCHY_SPEC_ADAPT", "0")
    monkeypatch.setenv("MLX_OMARCHY_SDPA_SPLIT_ROWS", "1")
    prompt = Tokens([1, 2, 3, 4])
    # Two target layers and one drafter. Force every proposal to be rejected.
    cache = [Layer(), Layer(), Layer()]
    steps = decode(prompt, Model(2, 9), Model(1, 61), prompt_cache=cache, kv_bits=8,
                   num_draft_tokens=3, quantized_kv_start=start, prefill_step_size=2,
                   sampler=lambda scores: scores, max_tokens=8)
    if stop:
        ids = [next(steps)[0] for _ in range(3)]
        steps.close()
    else:
        ids = [row[0] for row in steps]
    assert ids == [9] * (3 if stop else 8)
    for layer in cache:
        assert layer.rows == prompt + ids[:-1]
        assert isinstance(layer, Packed) == (layer.offset >= start)


def test_conversion_updates_the_caller_before_the_next_layer(decode, monkeypatch):
    monkeypatch.setenv("MLX_OMARCHY_SDPA_SPLIT_ROWS", "1")
    cache = [Layer(), Layer(), Layer()]
    observed = []

    class SecondLayer(Layer):
        def to_quantized(self, **kwargs):
            observed.append(isinstance(cache[0], Packed))
            return super().to_quantized(**kwargs)

    cache[1] = SecondLayer()
    steps = decode(Tokens([1, 2, 3]), Model(2, 9), Model(1, 61), prompt_cache=cache,
                   kv_bits=8, quantized_kv_start=0, sampler=lambda scores: scores,
                   num_draft_tokens=2, max_tokens=4)
    assert next(steps)[0] == 9
    assert observed == [True]
    assert all(isinstance(layer, Packed) for layer in cache)
    steps.close()
    assert all(layer.rows == [1, 2, 3] for layer in cache)


@pytest.mark.parametrize("kind", ["accept", "reject", "lookup"])
@pytest.mark.parametrize("bits,start,skip", [(4, 5, 0), (8, 6, 3), (4, 4, 0), (8, 99, 0)])
def test_verify_quantizes_only_committed_rows(decode, monkeypatch, kind, bits, start, skip):
    monkeypatch.setenv("MLX_OMARCHY_SPEC_ADAPT", "0")
    monkeypatch.setenv("MLX_OMARCHY_SDPA_SPLIT_ROWS", "1")

    class Target(Model):
        def __call__(self, ids, cache):
            # Make the format visible in every prediction without numerical noise.
            self.token = 31 if isinstance(cache[0], Packed) else 9
            widths.append(len(ids))
            return super().__call__(ids, cache)

    widths = []
    prompt = Tokens([9, 9, 9, 9])
    draft = None if kind == "lookup" else Model(1, 61 if kind == "reject" else 9)
    layers = [Layer(prompt[:skip]) for _ in range(1 if draft is None else 2)]
    steps = decode(prompt[skip:], Target(1, 9), draft, prompt_cache=layers, kv_bits=bits,
                   quantized_kv_start=start, sampler=lambda scores: scores,
                   num_draft_tokens=3, max_tokens=10)
    ids = [step[0] for step in steps]
    assert ids == [9 if len(prompt) + i <= start else 31 for i in range(10)]
    if kind != "lookup":
        assert max(widths[1 if not skip else 0:]) > 1
    for layer in layers:
        assert isinstance(layer, Packed) == (layer.offset >= start)


@pytest.mark.parametrize("bits", [4, 8])
@pytest.mark.parametrize("lookup", [False, True])
def test_single_row_conversion_filters_the_token_before_yield(decode, monkeypatch, bits, lookup):
    monkeypatch.setenv("MLX_OMARCHY_SPEC_ADAPT", "0")
    monkeypatch.setenv("MLX_OMARCHY_SDPA_SPLIT_ROWS", "1")
    histories = []

    def processor(tokens, scores):
        histories.append(list(tokens))
        return Tokens([40 + len(tokens)])  # Replace the target's unfiltered ID of 9.

    # One prompt ID and a conversion at row two force two single-row steps.
    layers = [Layer()] if lookup else [Layer(), Layer()]
    draft = None if lookup else Model(1, 61)
    steps = decode(Tokens([15]), Model(1, 9), draft, prompt_cache=layers,
                   logits_processors=[processor], sampler=lambda scores: scores,
                   kv_bits=bits, quantized_kv_start=2, num_draft_tokens=3, max_tokens=2)
    assert [row[0] for row in steps] == [41, 42]
    assert histories == [[15], [15, 41]]
    assert all(isinstance(layer, Packed) and layer.rows == [15, 41] for layer in layers)


@pytest.mark.parametrize("lookup", [False, True])
@pytest.mark.parametrize("length,start", [(1, 0), (4, 4), (4, 5)])
def test_prefill_only_never_yields_at_conversion(decode, monkeypatch, lookup, length, start):
    monkeypatch.setenv("MLX_OMARCHY_SDPA_SPLIT_ROWS", "1")
    prompt = Tokens(range(1, length + 1))
    draft = None if lookup else Model(1, 61)
    layers = [Layer()] if lookup else [Layer(), Layer()]
    steps = decode(prompt, Model(1, 9), draft, prompt_cache=layers, kv_bits=4,
                   quantized_kv_start=start, sampler=lambda scores: scores,
                   max_tokens=0, num_draft_tokens=3)
    try:
        assert next(steps, None) is None
    finally:
        steps.close()
    assert layers[0].rows == prompt
    assert isinstance(layers[0], Packed) == (start <= length)
    if not lookup:
        assert layers[1].rows == prompt[:-1]


@pytest.mark.parametrize("phase", ["draft", "verify", "second_verify", "before_forward"])
def test_sampler_exception_discards_only_uncommitted_rows(decode, monkeypatch, phase):
    monkeypatch.setenv("MLX_OMARCHY_SPEC_ADAPT", "0")
    monkeypatch.setenv("MLX_OMARCHY_SDPA_SPLIT_ROWS", "1")
    calls = 0

    class Target(Model):
        def __call__(self, ids, cache):
            if phase == "before_forward" and len(ids) > 1:
                raise ValueError("failed before target write")
            return super().__call__(ids, cache)

    def sample(scores):
        nonlocal calls
        calls += 1
        if calls == {"draft": 3, "verify": 4, "second_verify": 8}.get(phase):
            raise ValueError("sampler failed")
        return scores

    prompt = Tokens([12, 13, 14, 15])
    layers = [Layer(), Layer()]
    steps = decode(prompt, Target(1, 50), Model(1, 50), prompt_cache=layers,
                   sampler=sample, num_draft_tokens=3, max_tokens=10, prefill_step_size=1)
    with pytest.raises(ValueError, match="failed"):
        list(steps)
    expected = prompt + ([50] * 4 if phase == "second_verify" else [])
    assert layers[0].rows == (prompt[:-1] if phase in ("draft", "before_forward") else expected)
    assert layers[1].rows == expected


def test_catch_up_keeps_the_accepted_id_in_processor_history(site):
    from tests.test_mlxlm_kv_precision_boundary import _run_cpu

    _run_cpu(r"""
import sys, types
pkg = types.ModuleType("mlx_lm")
pkg.__path__ = [sys.argv[1]]
sys.modules["mlx_lm"] = pkg
import mlx.core as mx
from mlx_lm.generate import speculative_generate_step
from mlx_lm.models.cache import KVCache

class Model:
    layers = [None]

    def __call__(self, ids, cache):
        rows = ids.shape[1]
        data = mx.ones((1, 1, rows, 64))
        cache[0].update_and_fetch(data, data)
        return mx.zeros((1, rows, 64))

def processor(tokens, scores):
    return mx.where(mx.arange(64)[None, :] == tokens.size, 0.0, -1.0)

for start in (0, 6, 99):
    steps = speculative_generate_step(
        mx.array([15]), Model(), Model(), prompt_cache=[KVCache(), KVCache()],
        logits_processors=[processor], kv_bits=4, kv_group_size=64,
        quantized_kv_start=start, num_draft_tokens=3, max_tokens=10, prefill_step_size=1,
    )
    ids = [row[0] for row in steps]
    assert ids == list(range(1, 11)), (start, ids)
""", site)
