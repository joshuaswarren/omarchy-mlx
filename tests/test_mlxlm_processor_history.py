"""Each sampler row must see the same causal prefix as its model call."""
import ast
from collections import deque
from contextlib import nullcontext
import functools
import math
import os
from queue import Queue
import runpy
from types import SimpleNamespace as NS

import pytest

from tests.test_apply_mlxlm_series import _apply, _pristine_venv
from tests.test_mlxlm_generation_failure import (
    _done_response, _request_args, _worker, cache_module,
)


class Array(list):
    """One token or one (causal prefix, next ID) pair per row."""

    dtype = int

    def __init__(self, values=(), dtype=None):
        super().__init__(values)

    def __getitem__(self, index):
        if index is None:
            return self
        if isinstance(index, tuple):
            rows = index[1]
            return self[rows] if isinstance(rows, slice) else Array([self[rows]])
        result = super().__getitem__(index)
        return Array(result) if isinstance(index, slice) else result

    size = property(len)
    astype = squeeze = lambda self, *args: self
    __sub__ = lambda self, other: self
    tolist = lambda self: list(self)
    item = lambda self: self[0]


def noop(*args, **kwargs):
    pass


def concatenate(parts, axis=0):
    return Array(value for part in parts for value in part)


@pytest.fixture(scope="module", params=["0.31.3", "0.32.0"])
def installed(request, tmp_path_factory):
    root = _pristine_venv(tmp_path_factory.mktemp("processors"), request.param)
    result = _apply(root)
    assert result.returncode == 0, result.stdout[-400:] + result.stderr[-400:]
    site = root / "lib/python3.11/site-packages/mlx_lm"
    server = site / "server.py"
    cache = cache_module(server)
    mx = NS(array=Array, uint32=int, stream=nullcontext, concat=concatenate,
            concatenate=concatenate, eval=noop, async_eval=noop, clear_cache=noop,
            logsumexp=noop, default_device=noop, default_stream=noop)
    ns = dict(
        os=os, math=math, functools=functools, mx=mx, cache=cache,
        can_trim_prompt_cache=cache.can_trim_prompt_cache, trim_prompt_cache=cache.trim_prompt_cache,
        generation_stream=None, DEFAULT_QUANTIZED_KV_START=0,
        _SEAL_KV=False, _TRACKK_KV=False,
        maya=NS(**runpy.run_path(str(site / "omarchy_maya.py"))),
        _omarchy_prefill_headroom_bytes=noop, _omarchy_prefill_retained_layers=noop,
        _omarchy_prefill_step=lambda step, *args: step, _omarchy_prefill_chunk=lambda n, _: n,
        _omarchy_prefill_keep_cache=lambda _: False, _omarchy_reserve_kv=noop,
        _omarchy_verify_pass=nullcontext,
    )
    module = ast.parse("from __future__ import annotations\n")
    names = {"_SerialProcessors", "_processor_history", "_extend_history",
             "_SpeculativeCache", "_BaseCache", "CacheList", "RotatingKVCache",
             "KVCache", "QuantizedKVCache", "BatchKVCache", "BatchQuantizedKVCache",
             "_entry_offset", "maybe_quantize_kv_cache",
             "_quantize_uniform_entry", "_omarchy_kv_prefill_rows",
             "_omarchy_spec_layers", "_omarchy_spec_trim_only", "_omarchy_spec_verify",
             "generate_step", "speculative_generate_step"}
    for path in (server, site / "models/cache.py", site / "generate.py"):
        module.body.extend(node for node in ast.parse(path.read_text()).body
                           if getattr(node, "name", None) in names)
    exec(compile(module, str(site / "generate.py"), "exec"), ns)
    # The 0.31.3 generator checks whether a reused cache can rewind.
    cache.KVCache = ns["KVCache"]
    cache.QuantizedKVCache = ns["QuantizedKVCache"]
    return server, request.param, NS(**ns)


class Layer:
    nbytes = 8

    def __init__(self, ids):
        self.state = list(ids)

    @property
    def offset(self):
        return len(self.state)

    def is_trimmable(self):
        return True

    def trim(self, count):
        if count:
            del self.state[-count:]
        return count


class Convertible(Layer):
    def to_quantized(self, *, group_size, bits):
        # Rows before and after replacement must keep the same causal history.
        assert self.offset == 8 and bits == 4
        return Layer(self.state)


class Model:
    layers = [0]

    def __init__(self, reject=False):
        self.reject = reject

    def __call__(self, ids, cache):
        rows = Array()
        for token in ids:
            cache[0].state.append(token)
            # Reject partway through some draft runs. Accept others in full.
            next_id = 30 if self.reject and token in (5, 10) else token + 1
            rows.append((cache[0].state[:], next_id))
        return rows


def serial_arguments(installed, prompt, prefix, settings, processor):
    server, pin, g = installed
    received = {}

    def stream_generate(**kwargs):
        received.update(kwargs)
        token = _done_response(1, kwargs["prompt"])
        token.text = "ok"
        yield token

    args = _request_args()
    args.seed, args.num_draft_tokens = None, 3
    args.logprobs = False
    args.logits = NS(repetition_penalty=0, presence_penalty=0, frequency_penalty=0)
    for name, size in settings.items():
        setattr(args.logits, name + "_penalty", 2)
        setattr(args.logits, name + "_context_size", size)
    if not settings:
        args.logits.logit_bias = {7: 1}
    worker = _worker(server, deque(), extra_ns={
        "os": os, "mx": g.mx, "cache_utils": g.cache, "stream_generate": stream_generate,
        "_make_logits_processors": lambda _: [processor], "_LOGPROB_READ_FORCED": False,
        "_SerialProcessors": getattr(g, "_SerialProcessors", None),
        "make_prompt_cache": lambda _: [Layer([])],
    })
    provider = worker.model_provider
    provider.model, provider.tokenizer = provider.load()
    provider.draft_model = None
    provider.cli_args.kv_group_size, provider.cli_args.quantized_kv_start = 64, 0
    worker._effective_kv_bits = lambda: None
    stops = NS(make_state=lambda: None, match=lambda *_: (None, None, "normal"),
               matcher=lambda: NS(advance=lambda _: False))
    worker._make_state_machine = lambda *a, **kw: (stops, None)
    if prefix:
        worker.prompt_cache.insert_cache("model", prompt[:prefix], [Layer(prompt[:prefix])])
    q = Queue()
    worker._serve_single((q, prompt, args), *([None] if pin == "0.32.0" else []))
    assert q.get_nowait().prompt_cache_count == prefix
    assert q.get_nowait()[1] == 7
    assert q.get_nowait() is None
    assert received["prompt"] == prompt[prefix:]
    return received["logits_processors"]


@pytest.mark.parametrize("route,prefix,settings,window", [
    ("plain", 0, {"presence": 20}, 20),
    ("plain", 2, {"repetition": 3, "frequency": 5}, 5),
    ("plain", 5, {"presence": 2, "frequency": 0}, 0),
    ("plain", 2, {}, 1),
    ("lookup", 0, {"presence": 4}, 4),
    ("accept", 2, {"frequency": 5}, 5),
    ("reject", 0, {"repetition": 3}, 3),
    ("reject", 5, {"presence": 0}, 0),
    ("convert", 5, {"presence": 4, "frequency": 6}, 6),
    ("standalone", 0, None, 0),
])
def test_history_matches_every_model_row(installed, route, prefix, settings, window, monkeypatch):
    monkeypatch.setenv("MLX_OMARCHY_NO_TTFT_EARLY_SUBMIT", "1")
    monkeypatch.setenv("MLX_OMARCHY_DEFER_TOKENS", "0")
    monkeypatch.setenv("MLX_OMARCHY_SDPA_SPLIT_ROWS", "1")
    monkeypatch.setenv("MLX_OMARCHY_SPEC_ADAPT", "0")
    prompt = [2, 7, 3, 9, 7, 3]
    seen = []

    def processor(tokens, logits):
        causal, selected = logits[0]
        assert list(tokens) == causal[-window:]
        seen.append(selected)
        return logits

    processors = ([processor] if settings is None else
                  serial_arguments(installed, prompt, prefix, settings, processor))
    g = installed[2]
    layer = Convertible if route == "convert" else Layer
    layers = [layer(prompt[:prefix])]
    kwargs = dict(prompt=Array(prompt[prefix:]), model=Model(), max_tokens=12,
                  logits_processors=processors, prompt_cache=layers, prefill_step_size=2,
                  sampler=lambda rows: Array(row[1] for row in rows))
    if route in ("plain", "standalone"):
        steps = g.generate_step(**kwargs)
    else:
        draft = None
        if route != "lookup":
            draft = Model(reject=route in ("reject", "convert"))
            layers.append(layer(prompt[:prefix]))
        if route == "convert":
            kwargs.update(kv_bits=4, quantized_kv_start=8)
        steps = g.speculative_generate_step(**kwargs, draft_model=draft, num_draft_tokens=3)
    assert [row[0] for row in steps] == list(range(4, 16))
    assert seen
    if route in ("reject", "convert"):
        assert 30 in seen
    if route == "convert":
        assert all(type(entry) is Layer for entry in layers)
