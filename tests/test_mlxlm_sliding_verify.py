"""Rejected verification rows must leave rotating target and draft caches at the accepted prefix."""
import ast
from contextlib import nullcontext
import functools
import math
import os
import runpy
from types import SimpleNamespace as NS

import pytest

from tests.test_mlxlm_speculative_lookup import site


class Rows(list):
    """One integer per position, standing in for either a KV row or its top ID."""

    dtype = int
    size = property(len)

    @property
    def shape(self):
        return 1, 1, len(self), 1

    def __getitem__(self, key):
        if key is None:
            return self
        if isinstance(key, tuple):
            key = key[-2]
        value = super().__getitem__(key)
        return Rows(value) if isinstance(key, slice) else value

    def __setitem__(self, key, value):
        super().__setitem__(key[-2] if isinstance(key, tuple) else key, value)

    def __sub__(self, _):
        return self

    def astype(self, _):
        return self

    squeeze = astype

    def item(self):
        return self[0]

    def tolist(self):
        return list(self)


def noop(*args, **kwargs):
    pass


@pytest.fixture(scope="module")
def decoder(site):
    mx = NS(array=lambda rows, *args: Rows(rows), uint32=int, stream=nullcontext,
            zeros=lambda shape, *args: Rows([0] * shape[2]), logsumexp=noop,
            eval=noop, async_eval=noop, clear_cache=noop,
            concatenate=lambda parts, axis=0: Rows(v for part in parts for v in part))
    ns = dict(mx=mx, os=os, math=math, functools=functools, generation_stream=None,
              DEFAULT_QUANTIZED_KV_START=0, maybe_quantize_kv_cache=noop,
              _omarchy_verify_pass=nullcontext,
              maya=NS(**runpy.run_path(str(site / "omarchy_maya.py"))))
    names = {"_SpeculativeCache", "_BaseCache", "CacheList", "KVCache", "RotatingKVCache",
             "QuantizedKVCache", "can_trim_prompt_cache", "trim_prompt_cache",
             "_omarchy_kv_prefill_rows",
             "_omarchy_snapshot", "_omarchy_restore", "_processor_history",
             "_extend_history", "speculative_generate_step"}
    module = ast.parse("from __future__ import annotations\n")
    for path in (site / "models/cache.py", site / "generate.py"):
        for node in ast.parse(path.read_text()).body:
            name = getattr(node, "name", "")
            if name in names or name.startswith("_omarchy_spec_"):
                module.body.append(node)
    exec(compile(module, str(site / "generate.py"), "exec"), ns)
    ns["cache"] = NS(**ns)
    return NS(**ns)


class Model:
    layers = [0]

    def __init__(self, draft=False):
        self.draft = draft

    def __call__(self, ids, cache):
        layers = getattr(cache[0], "caches", cache)
        pos = layers[-1].offset
        for layer in layers:
            layer.update_and_fetch(Rows(ids), Rows(ids))
        # Accept some complete draft runs, then force rejection inside a run.
        return Rows(61 if self.draft and n % 5 == 0 else n + 1
                    for n in range(pos + 1, pos + 1 + len(ids)))


@pytest.mark.parametrize("ring_side", ["target", "draft"])
def test_rowwise_model_does_not_leave_rejected_rows(decoder, monkeypatch, ring_side):
    monkeypatch.setenv("MLX_OMARCHY_SPEC_ADAPT", "0")
    monkeypatch.setenv("MLX_OMARCHY_SDPA_SPLIT_ROWS", "1")

    class RowModel(Model):
        def __call__(self, ids, cache):
            out = Rows()
            for token in ids:
                out.extend(super().__call__(Rows([token]), cache))
            return out

    ring = decoder.RotatingKVCache(4, keep=1)
    if ring_side == "target":
        prompt = [1, 2, 3, 4, 5]
        target, draft = RowModel(), Model(draft=True)
        layers = [ring, decoder.KVCache()]
        count = 1
    else:
        prompt = [1]
        target, draft = Model(), RowModel(draft=True)
        layers = [decoder.KVCache(), ring]
        count = 5
    steps = decoder.speculative_generate_step(
        Rows(prompt), target, draft, prompt_cache=layers,
        prefill_step_size=1, sampler=lambda scores: scores,
        num_draft_tokens=3, max_tokens=12,
    )
    try:
        result = [next(steps)[0] for _ in range(count)]
    finally:
        steps.close()
    committed = prompt + result
    # The final yielded token has not been fed back through the model yet.
    fed = committed[:-1]
    assert ring._temporal_order(ring.keys) == fed[:1] + fed[-3:]


@pytest.mark.parametrize("kind", ["dense", "wrap", "hybrid"])
@pytest.mark.parametrize("written", [0, 1, 3])
def test_failed_verify_restores_the_pre_call_prefix(decoder, monkeypatch, kind, written):
    """A failed call can leave each layer at a different position."""
    monkeypatch.setenv("MLX_OMARCHY_SDPA_SPLIT_ROWS", "1")
    monkeypatch.setenv("MLX_OMARCHY_SPEC_ADAPT", "0")

    class Recurrent:
        def __init__(self):
            self.state = []

        def is_trimmable(self):
            return False

        def update_and_fetch(self, keys, values):
            self.state.extend(keys)

    class Broken(Model):
        def __call__(self, ids, cache):
            if len(ids) == 1:
                return super().__call__(ids, cache)
            first, second, last = cache[0].caches
            # The first layer can wrap in place. The second writes a
            # different number of rows. The final layer never runs.
            for token in ids[:written]:
                first.update_and_fetch(Rows([token]), Rows([token]))
            if written > 1:
                second.update_and_fetch(Rows(ids[:1]), Rows(ids[:1]))
            raise RuntimeError("interrupted verify")

    prompt = Rows([1, 2, 3, 4, 5, 6, 7, 8])
    first = decoder.KVCache() if kind == "dense" else decoder.RotatingKVCache(4, keep=1)
    second = Recurrent() if kind == "hybrid" else decoder.KVCache()
    last, draft = decoder.KVCache(), decoder.KVCache()
    target = decoder.CacheList(first, second, last)
    rows = decoder.speculative_generate_step(
        prompt, Broken(), Model(draft=True), prompt_cache=[target, draft],
        prefill_step_size=1, num_draft_tokens=3, max_tokens=8, sampler=lambda scores: scores,
    )
    with pytest.raises(RuntimeError, match="interrupted verify"):
        next(rows)
    prefix = prompt[:-1]
    assert first.offset == last.offset == len(prefix)
    if kind == "dense":
        assert first.keys[:first.offset] == prefix
    else:
        assert first._temporal_order(first.keys) == prefix[:1] + prefix[-3:]
        assert first._temporal_order(first.values) == prefix[:1] + prefix[-3:]
    if kind == "hybrid":
        assert second.state == prefix
    else:
        assert second.offset == len(prefix) and second.keys[:second.offset] == prefix
    assert last.keys[:last.offset] == prefix
    assert draft.offset == len(prompt) and draft.keys[:draft.offset] == prompt


@pytest.mark.parametrize("window", [4, 10, 32])
@pytest.mark.parametrize("route", ["lookup", "target", "draft", "nested"])
@pytest.mark.parametrize("stop", [False, True])
def test_rejection_at_the_window_boundary(decoder, monkeypatch, route, window, stop):
    monkeypatch.setenv("MLX_OMARCHY_SDPA_SPLIT_ROWS", "1")
    monkeypatch.setenv("MLX_OMARCHY_SPEC_ADAPT", "0")
    prompt = [1, 2, 5, 6, 7, 8, 1, 2]
    ring = decoder.RotatingKVCache(window, keep=1)
    target = decoder.KVCache() if route == "draft" else ring
    if route == "nested":
        target = decoder.CacheList(decoder.KVCache(), ring)
    cache = [target]
    draft = None
    if route != "lookup":
        draft = Model(draft=True)
        cache.append(ring if route == "draft" else decoder.KVCache())

    steps = decoder.speculative_generate_step(
        Rows(prompt), Model(), draft, prompt_cache=cache, prefill_step_size=3,
        sampler=lambda scores: scores, num_draft_tokens=3, max_tokens=12,
    )
    if stop:
        ids = [next(steps)[0] for _ in range(2)]
        steps.close()
    else:
        ids = [row[0] for row in steps]
    assert ids == list(range(9, 11 if stop else 21))
    committed = prompt + ids
    for entry in cache:
        for layer in getattr(entry, "caches", [entry]):
            assert len(committed) - 2 <= layer.offset <= len(committed)
            expected = committed[:layer.offset]
            if layer is ring:
                stored = layer._temporal_order(layer.keys)
                if len(stored) > window:
                    stored = stored[:1] + stored[-(window - 1):]
                if len(expected) > window:
                    expected = expected[:1] + expected[-(window - 1):]
                assert stored == expected
            else:
                assert layer.keys[:layer.offset] == expected


@pytest.mark.parametrize("offset, width", [(30, 4), (32, 3), (61, 4), (63, 40)])
def test_draft_rollback_saves_only_the_rows_at_risk(decoder, monkeypatch, offset, width):
    ring = decoder.RotatingKVCache(32, keep=2)
    for token in range(offset):
        ring.update_and_fetch(Rows([token]), Rows([-token]))
    before = ring._idx, list(ring.keys), list(ring.values)
    copies = []

    def record_copy(rows, memo):
        copies.append(len(rows))
        return Rows(rows)

    monkeypatch.setattr(Rows, "__deepcopy__", record_copy, raising=False)
    saved = decoder._omarchy_spec_snapshot([ring], width, draft=True)
    for token in range(offset, offset + width):
        ring.update_and_fetch(Rows([token]), Rows([-token]))
    decoder._omarchy_spec_restore([ring], saved, width)
    assert ring.offset == offset
    assert ring._idx == before[0]
    assert ring.keys[:min(offset, 32)] == before[1][:min(offset, 32)]
    assert ring.values[:min(offset, 32)] == before[2][:min(offset, 32)]
    assert sum(copies) <= 2 * min(width, ring.max_size - ring.keep)


@pytest.mark.parametrize("hybrid", [False, True])
@pytest.mark.parametrize("stop", [False, True])
def test_trim_verified_window_without_extra_model_calls(decoder, monkeypatch, hybrid, stop):
    monkeypatch.setenv("MLX_OMARCHY_SPEC_ADAPT", "0")
    monkeypatch.setenv("MLX_OMARCHY_SDPA_SPLIT_ROWS", "1")
    calls = []

    class Recurrent:
        def __init__(self):
            self.state = []

        def is_trimmable(self):
            return False

        def update_and_fetch(self, keys, values):
            self.state.extend(keys)

    class Target(Model):
        def __call__(self, ids, cache):
            calls.append(len(ids))
            return super().__call__(ids, cache)

    class Drafter(Model):
        def __call__(self, ids, cache):
            super().__call__(ids, cache)
            return Rows([61] * len(ids))

    prompt = [1, 2, 5, 6, 7, 8, 1, 2]
    ring = decoder.RotatingKVCache(4, keep=1)
    other = Recurrent() if hybrid else decoder.KVCache()
    steps = decoder.speculative_generate_step(
        Rows(prompt), Target(), Drafter(), prefill_step_size=3,
        prompt_cache=[decoder.CacheList(other, ring), decoder.KVCache()],
        sampler=lambda scores: scores, num_draft_tokens=3, max_tokens=4,
    )
    ids = [next(steps)[0]] if stop else [row[0] for row in steps]
    steps.close()
    assert ids == ([9] if stop else [9, 10, 11, 12])
    committed = prompt + ids[:-1]
    assert ring.offset == len(committed)
    assert ring._temporal_order(ring.keys) == committed[:1] + committed[-3:]
    assert (other.state if hybrid else other.keys[:other.offset]) == committed
    # Only a recurrent layer needs a full replay of the accepted prefix.
    widths = [4] if stop else [4, 4, 3, 2]
    assert calls == [3, 3, 1] + ([n for w in widths for n in (w, 1)] if hybrid else widths)


@pytest.mark.parametrize("stop", [False, True])
def test_partial_draft_replays_one_packed_row_at_a_time(decoder, monkeypatch, stop):
    monkeypatch.setenv("MLX_OMARCHY_SPEC_ADAPT", "0")
    monkeypatch.setenv("MLX_OMARCHY_SDPA_SPLIT_ROWS", "1")
    calls = []

    class Draft(Model):
        def __call__(self, ids, cache):
            calls.append((cache[0].offset, len(ids)))
            out = super().__call__(ids, cache)
            return Rows([61]) if cache[0].offset == 9 else out

    ring = decoder.RotatingKVCache(4, keep=1)
    ring.bits = 4
    steps = decoder.speculative_generate_step(
        Rows(range(1, 9)), Model(), Draft(), prefill_step_size=1,
        prompt_cache=[decoder.KVCache(), ring], sampler=lambda scores: scores,
        num_draft_tokens=3, max_tokens=7,
    )
    try:
        ids = [next(steps)[0] for _ in range(2)] if stop else [row[0] for row in steps]
    finally:
        steps.close()
    # Input 8 is accepted, input 9 causes a disagreement. Restore and
    # replay both IDs in the same order and shapes as ordinary decode.
    assert calls[7:12] == [(7, 1), (8, 1), (9, 1), (7, 1), (8, 1)]
    assert all(width == 1 for _, width in calls)
    assert ids == list(range(9, 11 if stop else 16))
