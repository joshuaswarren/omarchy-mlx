# Copyright © 2026 Joshua Warren / mlx-omarchy contributors.
# SPDX-License-Identifier: MIT
"""Exercise the real pinned server, batch generator and sampling on a CPU fixture."""

import json
import os
from pathlib import Path
import subprocess
import sys

import pytest


REPO = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def site(tmp_path_factory):
    from tests.test_apply_mlxlm_series import _patched_mlx_lm

    return _patched_mlx_lm(tmp_path_factory.mktemp("rolling"), "0.32.0").parent


@pytest.mark.parametrize("width", [1, 4])
def test_rolling_decode_parity(site, width):
    results = []
    for arm in ("0", "1"):
        run = subprocess.run(
            [sys.executable, __file__, str(site), str(REPO / "scripts"), str(width)],
            env=dict(os.environ, MLX_OMARCHY_SERVER_ROLLING_BATCH=arm,
                     MLX_OMARCHY_SERVER_ASYNC_DETOKENIZE=arm,
                     MLX_OMARCHY_SERVER_LOGPROB_READ="0"),
            text=True, capture_output=True, timeout=120, check=False,
        )
        assert run.returncode == 0, run.stdout + run.stderr
        print(run.stdout, end="")
        results.append(json.loads(run.stdout.splitlines()[-1]))

    baseline, candidate = results
    assert baseline["responses"] == candidate["responses"]
    assert baseline["pending_at_first_step"] == 0
    assert candidate["pending_at_first_step"] == 8 - width
    assert baseline["detok"] == ["worker"]
    assert candidate["detok"] == [f"request-{i}" for i in range(8)]
    for result in results:
        normal, with_logprobs, eos, *_ = result["responses"]
        assert len(normal) == 5 and normal[-1][2] == "length"
        assert all(row[3:] == [None, None] for row in normal)
        assert all(row[3] is not None and len(row[4]) == 1 for row in with_logprobs)
        assert eos == [[5, "", "stop", None, None]]


def _run(site, scripts, width):
    from concurrent.futures import ThreadPoolExecutor
    from queue import Queue
    import threading
    from types import SimpleNamespace as NS

    sys.path[:0] = [site, scripts]
    import mlx.core as mx
    import mlx_lm.server as sm
    from mlx_lm.models.cache import KVCache
    from mlx_lm.tokenizer_utils import NaiveStreamingDetokenizer, TokenizerWrapper
    from mlx_provenance import native_provenance, provenance_line
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers
    from transformers import PreTrainedTokenizerFast

    provenance = native_provenance(upstream_cpu=True)
    print(provenance_line(provenance), flush=True)
    ready = threading.Event()
    detok_threads = set()
    first_step = []
    width = int(width)
    clients_count = 8

    class Model:
        layers = [None]

        def __call__(self, inputs, cache):
            kv = inputs[:, None, :, None].astype(mx.float32)
            cache[0].update_and_fetch(kv, kv)
            following = mx.where(inputs == 4, 5, (inputs % 3) + 1)
            return -mx.abs(following[..., None] - mx.arange(6)).astype(mx.float32)

    class Detokenizer(NaiveStreamingDetokenizer):
        def add_token(self, token):
            detok_threads.add(threading.current_thread().name)
            super().add_token(token)

        def finalize(self):
            detok_threads.add(threading.current_thread().name)
            super().finalize()

    class Ingress(Queue):
        def put(self, item):
            super().put(item)
            if self.qsize() == clients_count:
                ready.set()

    raw = Tokenizer(models.WordLevel({"?": 0, "x": 1, "y": 2, "z": 3, "stop": 4, "<eos>": 5},
                                     unk_token="?"))
    raw.pre_tokenizer = pre_tokenizers.Whitespace()
    raw.decoder = decoders.Fuse()
    fast = PreTrainedTokenizerFast(tokenizer_object=raw, unk_token="?", eos_token="<eos>")
    tokenizer = TokenizerWrapper(fast, Detokenizer, eos_token_ids={5})
    model = Model()

    class Provider:
        is_batchable = True
        model_key = ("test", None, None)
        cli_args = NS(prompt_cache_bytes=None, decode_concurrency=width,
                      prompt_concurrency=width, prefill_step_size=512, kv_bits=None,
                      kv_group_size=64, quantized_kv_start=0)

        def request_key(self, *_):
            return self.model_key

        def load_default(self):
            threading.current_thread().name = "worker"
            assert ready.wait(timeout=15)

        def load(self, *_):
            return model, tokenizer

        def reset(self):
            pass

    class ForbiddenRead:
        def __getitem__(self, _):
            raise AssertionError("unexpected sampled logprob read")

        def argpartition(self, *_):
            raise AssertionError("unexpected top-logprob read")

    class ObservedBatch(sm.BatchGenerator):
        reporting_uids = set()

        def insert_segments(self, **kwargs):
            uids = super().insert_segments(**kwargs)
            if kwargs["segments"][0][0][0] == 2:
                self.reporting_uids.update(uids)
            return uids

        def next(self):
            if not first_step:
                first_step.append(server.requests.qsize())
            prompts, responses = super().next()
            for response in responses:
                if response.uid not in self.reporting_uids:
                    response.logprobs = ForbiddenRead()
            return prompts, responses

    sm.BatchGenerator = ObservedBatch
    server = sm.ResponseGenerator(Provider(), sm.LRUPromptCache(max_size=0))
    server.requests = Ingress()

    def request(i):
        threading.current_thread().name = f"request-{i}"
        args = sm.GenerationArguments(
            model=sm.ModelDescription("test", "default_model", None),
            sampling=sm.SamplingArguments(temperature=0, top_p=1, top_k=0, min_p=0,
                                          xtc_probability=0, xtc_threshold=0.1),
            logits=sm.LogitsProcessorArguments(logit_bias=None, repetition_penalty=0,
                                               repetition_context_size=20, presence_penalty=0,
                                               presence_context_size=20, frequency_penalty=0,
                                               frequency_context_size=20),
            stop_words=[], max_tokens=5, num_draft_tokens=0, logprobs=(i == 1),
            top_logprobs=int(i == 1), seed=None, chat_template_kwargs=None,
        )
        prompt = ("y " if i == 1 else "x ") + "x " * 4094 + ("stop" if i == 2 else "x")
        req = sm.CompletionRequest("text", prompt, None, None, None)
        ctx, responses = server.generate(req, args)
        assert len(ctx.prompt) == 4096
        return [(r.token, r.text, r.finish_reason, r.logprob, r.top_tokens) for r in responses]

    try:
        with ThreadPoolExecutor(clients_count) as clients:
            output = list(clients.map(request, range(clients_count)))
    finally:
        server.stop_and_join()
    print(json.dumps(dict(responses=output, pending_at_first_step=first_step[0],
                          detok=sorted(detok_threads))))


if __name__ == "__main__":
    _run(*sys.argv[1:])
