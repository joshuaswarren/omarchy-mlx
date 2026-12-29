"""Exact cache hits still need an input token to produce the next logits."""
from collections import deque
from pathlib import Path
from queue import Queue
import subprocess
from types import SimpleNamespace

import pytest

from tests.test_apply_mlxlm_series import _pristine_venv
from tests.test_mlxlm_generation_failure import (
    _done_response, _request_args, _worker, cache_module,
)


@pytest.fixture(scope="module", params=["0.31.3", "0.32.0"])
def server(request, tmp_path_factory):
    root = _pristine_venv(tmp_path_factory.mktemp("exact-prompt"), request.param)
    site = root / "lib/python3.11/site-packages"
    series = "patches" if request.param == "0.31.3" else "patches/mlx-lm-0.32"
    patch = Path(__file__).resolve().parents[1] / series / "mlx-lm-exact-prompt.patch"
    subprocess.run(["patch", "-p1", "--fuzz=0", "--quiet"], cwd=site, check=True,
                   input=patch.read_bytes())
    return site / "mlx_lm/server.py"


class Layer:
    nbytes = 8

    def __init__(self, offset, trimmable=True):
        self.offset = offset
        self.trimmable = trimmable

    def is_trimmable(self):
        return self.trimmable

    def trim(self, count):
        assert self.trimmable and count == 1
        self.offset -= count
        return count


@pytest.mark.parametrize("prompt,trimmable,reuse", [
    ([1, 2, 3], True, 2),
    ([1, 2, 3], False, 0),
    ([1], True, 0),
])
def test_exact_hit_leaves_work_for_the_batch(server, prompt, trimmable, reuse):
    class Batch:
        def __init__(self, *args, **kwargs):
            pass

        def insert_segments(self, **kwargs):
            assert kwargs["segments"] == [[prompt[reuse:]]]
            assert kwargs["all_tokens"] == [prompt[:reuse]]
            if reuse:
                assert kwargs["caches"][0][0].offset == reuse
            else:
                assert kwargs["caches"] == [None]
            return [1]

        def extract_cache(self, ids):
            return {}

        def next(self):
            # Check before the completed response replaces the shorter entry.
            layers, rest = cache.fetch_nearest_cache("model", prompt)
            assert layers[0].offset == len(prompt) and rest == []
            return [], [_done_response(1, prompt)]

    q = Queue()
    requests = deque([(q, prompt, _request_args()), None])
    worker = _worker(server, requests, extra_ns={
        "BatchGenerator": Batch, "cache_utils": cache_module(server),
    })
    cache = worker.prompt_cache
    cache.insert_cache("model", prompt, [Layer(len(prompt), trimmable)])
    worker._generate()

    assert q.get_nowait().prompt_cache_count == reuse
    assert q.get_nowait()[1] == 7
    assert q.get_nowait() is None


@pytest.mark.parametrize("history", [False, True])
def test_single_request_replays_tokens_needed_by_the_sampler(server, history):
    inputs = []

    def stream_generate(*, prompt, prompt_cache, **kwargs):
        inputs.append((prompt, prompt_cache[0].offset))
        token = _done_response(1, prompt)
        token.text = "ok"
        yield token

    q = Queue()
    args = _request_args()
    args.seed, args.num_draft_tokens = None, 0
    prompt = [1, 2, 3]
    worker = _worker(server, deque([(q, prompt, args)]), extra_ns={
        "stream_generate": stream_generate, "cache_utils": cache_module(server),
        "_make_logits_processors": lambda _: [object()] if history else [],
        "make_prompt_cache": lambda _: [Layer(0)],
    })
    provider = worker.model_provider
    provider.model, provider.tokenizer = provider.load()
    provider.draft_model = None
    provider.cli_args.kv_bits = None
    provider.cli_args.kv_group_size = 64
    provider.cli_args.quantized_kv_start = 0
    # 0.31 uses a state machine, 0.32 a stop-sequence matcher.
    stops = SimpleNamespace(make_state=lambda: None, match=lambda *_: (None, None, "normal"),
                            matcher=lambda: SimpleNamespace(advance=lambda _: False))
    worker._make_state_machine = lambda *a, **kw: (stops, None)
    worker._is_batchable = lambda _: False
    worker.prompt_cache.insert_cache("model", prompt, [Layer(len(prompt))])
    worker._generate()

    assert inputs == [(prompt, 0) if history else ([3], 2)]
    assert q.get_nowait().prompt_cache_count == (0 if history else 2)
    assert q.get_nowait()[1] == 7
    assert q.get_nowait() is None


def test_partial_hit_and_miss_keep_their_suffix(server):
    worker = _worker(server, deque(), extra_ns={"cache_utils": cache_module(server)})
    worker.prompt_cache.insert_cache("model", [1, 2], [Layer(2, trimmable=False)])
    layers, rest = worker._fetch_prompt_cache("model", [1, 2, 3])
    assert layers[0].offset == 2 and rest == [3]
    assert worker._fetch_prompt_cache("other", [1, 2]) == (None, [1, 2])


@pytest.mark.parametrize("offsets", [(3, 3), (4, 3), (4, None)])
def test_exact_hit_requires_aligned_target_and_draft_caches(server, offsets):
    # A speculative result can include a final token missing from one or both caches.
    worker = _worker(server, deque(), extra_ns={"cache_utils": cache_module(server)})
    prompt = [1, 2, 3, 4]
    worker.prompt_cache.insert_cache("model", prompt, [Layer(n) for n in offsets])
    assert worker._fetch_prompt_cache("model", prompt) == (None, prompt)
