"""A serial continuation must resume exactly where the stored KV ends."""
from collections import deque
import os
from queue import Queue
from types import SimpleNamespace

import pytest

from tests.test_apply_mlxlm_series import _apply, _pristine_venv
from tests.test_mlxlm_generation_failure import (
    _done_response, _request_args, _worker, cache_module,
)


@pytest.fixture(scope="module", params=["0.31.3", "0.32.0"])
def server(request, tmp_path_factory):
    root = _pristine_venv(tmp_path_factory.mktemp("serial-cache"), request.param)
    result = _apply(root)
    assert result.returncode == 0, result.stdout[-400:] + result.stderr[-400:]
    source = root / "lib/python3.11/site-packages/mlx_lm/server.py"
    return source, request.param, cache_module(source)


class Layer:
    nbytes = 32

    def __init__(self, offset, trimmable=True):
        self.offset = offset
        self.trimmable = trimmable

    def is_trimmable(self):
        return self.trimmable

    def trim(self, count):
        assert self.trimmable
        self.offset -= count
        return count


def continuation(server, prompt, layers, *, draft=None, stop="length"):
    source, version, cache_types = server
    args = _request_args()
    args.seed, args.num_draft_tokens = None, 3
    args.max_tokens = 1 if stop == "length" else 16
    args.background = args.logprobs = False

    class Client(Queue):
        def put(self, item):
            if hasattr(item, "prompt"):
                self.ctx = item
            elif isinstance(item, tuple) and stop == "cancel":
                self.ctx._should_stop = True
            super().put(item)

    def generate(**kwargs):
        token = _done_response(1, prompt)
        token.text = "ok"
        token.finish_reason = {"eos": "stop", "length": "length"}.get(stop)
        yield token
        pytest.fail("generation continued after the stop")

    q = Client()
    target = object()
    worker = _worker(source, deque(), extra_ns={
        "stream_generate": generate, "cache_utils": cache_types,
        "os": os, "_LOGPROB_READ_FORCED": False,
        "make_prompt_cache": lambda model: list(layers if model is target else draft),
    })
    provider = worker.model_provider
    _, provider.tokenizer = provider.load()
    provider.model = target
    provider.draft_model = object() if draft else None
    provider.cli_args.kv_group_size = 64
    provider.cli_args.quantized_kv_start = 0
    worker._effective_kv_bits = lambda: None
    match = (None, (7,), None) if stop == "word" else (None, None, "normal")
    stops = SimpleNamespace(
        make_state=lambda: None, match=lambda *_: match,
        matcher=lambda: SimpleNamespace(advance=lambda _: stop == "word"),
    )
    worker._make_state_machine = lambda *a, **kw: (stops, None)
    request = (q, prompt, args)
    if version == "0.31.3":
        worker._serve_single(request)
    else:
        worker._serve_single(request, None)
    assert q.get_nowait() is q.ctx
    assert q.get_nowait()[1] == 7
    assert q.get_nowait() is None and q.empty()

    # Extend the key so the exact-hit fallback cannot hide a broken checkpoint.
    cache, rest = worker.prompt_cache.fetch_nearest_cache("model", prompt + [7, 8])
    return [layer.offset for layer in cache or ()], rest


@pytest.mark.parametrize("stop", ["eos", "word", "cancel"])
def test_deferred_readback_stops_at_the_delivered_token(server, monkeypatch, stop):
    monkeypatch.delenv("MLX_OMARCHY_PROMPT_LOOKUP", raising=False)
    monkeypatch.setenv("MLX_OMARCHY_DEFER_TOKENS", "8")
    # Only 0.31.3 runs ahead. The eager path already ends on the delivered token.
    end = 12 if server[1] == "0.31.3" else 4
    layers = [Layer(end), Layer(end)]
    assert continuation(server, [1, 2, 3], layers, stop=stop) == ([4, 4], [8])


def test_untrimmable_readback_and_eager_control(server, monkeypatch):
    monkeypatch.delenv("MLX_OMARCHY_PROMPT_LOOKUP", raising=False)
    monkeypatch.setenv("MLX_OMARCHY_DEFER_TOKENS", "8")
    prompt = [1, 2, 3]
    if server[1] == "0.31.3":
        for layers in ([Layer(12, False)], [Layer(12), Layer(11)], [Layer(None)]):
            assert continuation(server, prompt, layers, stop="eos") == ([], prompt + [7, 8])
        monkeypatch.setenv("MLX_OMARCHY_DEFER_TOKENS", "0")
    # Eager readback can keep a recurrent cache without offsets.
    assert continuation(server, prompt, [Layer(None, False)], stop="eos") == ([None], [8])


def test_lookup_bonus_token_is_replayed(server, monkeypatch):
    monkeypatch.setenv("MLX_OMARCHY_PROMPT_LOOKUP", "3")
    monkeypatch.setenv("MLX_OMARCHY_DEFER_TOKENS", "0")
    assert continuation(server, [1, 2, 3], [Layer(3)]) == ([3], [7, 8])
    assert continuation(server, [1, 2, 3], [Layer(4)]) == ([4], [8])


def test_target_and_draft_share_only_the_verified_prefix(server, monkeypatch):
    monkeypatch.delenv("MLX_OMARCHY_PROMPT_LOOKUP", raising=False)
    prompt = [1, 2, 3]
    assert continuation(server, prompt, [Layer(4)], draft=[Layer(3)]) == ([3, 3], [7, 8])
    assert continuation(server, prompt, [Layer(3)], draft=[Layer(4)]) == ([3, 3], [7, 8])
    assert continuation(server, prompt, [Layer(4)], draft=[Layer(None)]) == ([], prompt + [7, 8])


def test_verify_every_cache_layer_before_publication(server, monkeypatch):
    monkeypatch.setenv("MLX_OMARCHY_PROMPT_LOOKUP", "3")
    prompt = [1, 2, 3]
    miss = ([], prompt + [7, 8])
    types = server[2]
    # CacheList.offset only reports the first child.
    nested = types.CacheList(Layer(4), types.CacheList(Layer(4), Layer(None)))
    assert continuation(server, prompt, [nested]) == miss
    # ConcatenateKVCache.trim changes offset without slicing its backing state.
    concat = types.ConcatenateKVCache()
    concat.offset = 4
    assert continuation(server, prompt, [concat], draft=[Layer(3)]) == miss

    class Stuck(Layer):
        def trim(self, count):
            return count

    assert continuation(server, prompt, [Stuck(4)], draft=[Layer(3)]) == miss
    assert continuation(server, prompt, [Layer(2)]) == miss


def test_invalid_settings_do_not_send_a_second_completion(server, monkeypatch):
    # The generator has already delivered EOS. A bad setting at checkpoint
    # time must not enqueue an error after the response queue's sentinel.
    prompt = [1, 2, 3]
    miss = ([], prompt + [7, 8])
    monkeypatch.setenv("MLX_OMARCHY_PROMPT_LOOKUP", "²")
    assert continuation(server, prompt, [Layer(4)], stop="eos") == miss
    if server[1] == "0.31.3":
        monkeypatch.delenv("MLX_OMARCHY_PROMPT_LOOKUP")
        monkeypatch.setenv("MLX_OMARCHY_DEFER_TOKENS", "8x")
        assert continuation(server, prompt, [Layer(12)], stop="eos") == miss
