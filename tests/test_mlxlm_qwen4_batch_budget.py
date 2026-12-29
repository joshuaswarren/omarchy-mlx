# Copyright © 2026 Joshua Warren / mlx-omarchy contributors.
# SPDX-License-Identifier: MIT
import ast
from collections import deque
import gc
import logging
import os
from queue import Queue
import subprocess
from types import SimpleNamespace as NS

import pytest

from tests.test_apply_mlxlm_series import REPO, _apply, _pristine_venv
from tests.test_mlxlm_generation_failure import extract, prompt_cache

GIB = 1 << 30
TEXT = NS(layer_types=["linear_attention"] * 30 + ["full_attention"] * 10,
          num_key_value_heads=4, head_dim=256, indexer_kv_heads=1,
          indexer_head_dim=128, num_attention_heads=32)


@pytest.fixture(scope="module")
def sources(tmp_path_factory):
    root = _pristine_venv(tmp_path_factory.mktemp("qwen4-budget"), "0.32.0")
    patched = root / "lib/python3.11/site-packages/mlx_lm/server.py"
    baseline = patched.with_name("baseline.py")
    result = _apply(root)
    assert result.returncode == 0, result.stdout[-3000:] + result.stderr
    # Reverse only the candidate; both arms otherwise use the same stock series.
    patch = REPO / "patches/mlx-lm-0.32/mlx-lm-qwen4-batch-budget.patch"
    result = subprocess.run(["patch", "--reverse", "--fuzz=0", "-o", str(baseline),
                             str(patched)], input=patch.read_bytes(), capture_output=True)
    assert result.returncode == 0, result.stdout + result.stderr
    # Locate models/cache.py from either server source.
    return baseline, patched


@pytest.fixture(scope="module")
def budget(sources):
    source = sources[1]
    tree = ast.parse(source.read_text())
    node = next(n for n in tree.body if getattr(n, "name", None) == "_Qwen4BatchBudget")
    scope = {"_omarchy_prefill_headroom_bytes": lambda: 30 * GIB}
    exec(compile(ast.Module(body=[node], type_ignores=[]), str(source), "exec"), scope)
    return scope[node.name]


def test_padded_kv_and_dense_workspace(budget):
    policy = budget(TEXT, 30 * GIB)
    assert policy.kv_bytes == 4 * 10 * (4 * 256 + 128)
    assert policy.plan([4608] * 3, 4608, 2048) == (2048, None)
    assert policy.plan([], 32768 + 512, 2048)[0] == 512
    assert policy.plan([32768 + 512], 32768 + 512, 2048)[0] == 256
    assert policy.plan([32768 + 512] * 2, 32768 + 512, 2048) is None
    assert policy.plan([4608], 32768 + 512, 2048) is None
    assert policy.plan([32768 + 512], 4608, 2048) is None
    assert policy.plan([], 32768 + 512, 96)[0] == 96
    tight = budget(TEXT, 10 * GIB)
    assert tight.plan([], 32768 + 512, 2048)[0] >= 64
    assert tight.plan([32768 + 512], 32768 + 512, 2048) is None


def test_only_target_model_and_allocation_errors_trigger_backoff(budget, monkeypatch):
    assert budget.for_model(NS(model_type="qwen3_5")) is None
    model = NS(model_type="qwen4_moe", args=NS(text=TEXT))
    policy = budget.for_model(model)
    assert not policy.backoff(RuntimeError("VK_ERROR_DEVICE_LOST"))
    assert policy.long_slots == 2
    assert policy.backoff(RuntimeError("vkAllocateMemory failed: VK_ERROR_OUT_OF_DEVICE_MEMORY"))
    assert policy.plan([32768], 32768, 2048) is None
    assert policy.plan([], 32768, 2048)[0] == 256
    assert policy.backoff(MemoryError())
    assert policy.plan([], 32768, 2048)[0] == 128
    monkeypatch.setitem(budget.for_model.__func__.__globals__,
                        "_omarchy_prefill_headroom_bytes", lambda: None)
    assert budget.for_model(model) is None  # non-omarchy backend


def run_worker(source, budget, requests, *, inject_oom=False):
    """Run the real patched request loop against a bounded fake Vulkan heap."""
    widths, chunks, starts = [], [], []
    lru = prompt_cache(source)

    class Batch:
        def __init__(self, model, *, prefill_step_size, **kwargs):
            self.rows = {}
            self.prefill_step_size = prefill_step_size
            self.uid = 0

        def insert_segments(self, *, segments, **kwargs):
            prompt = segments[0][0]
            self.uid += 1
            self.rows[self.uid] = (prompt[0], len(prompt), 0)
            return [self.uid]

        def next(self):
            nonlocal inject_oom
            width = len(self.rows)
            longest = max(length for _, length, _ in self.rows.values())
            if longest >= 32768:
                widths.append(width)
                chunks.append(self.prefill_step_size)
                # Old 4 x 2048 x 32K-f32 path crosses the modeled scratch limit.
                if inject_oom or width * self.prefill_step_size > 4096:
                    inject_oom = False
                    raise RuntimeError("vkAllocateMemory failed: VK_ERROR_OUT_OF_DEVICE_MEMORY")
            done = []
            for uid, (tag, length, pos) in self.rows.items():
                pos += self.prefill_step_size
                self.rows[uid] = tag, length, pos
                if pos >= length:
                    done.append(NS(uid=uid, finish_reason="length", token=tag,
                                   all_tokens=[tag], prompt_cache=[], logprobs=None,
                                   current_state="normal", match_sequence=None))
            for response in done:
                del self.rows[response.uid]
            return [], done

        def close(self):
            self.rows.clear()

        def extract_cache(self, uids):
            assert not uids
            return {}

    tokenizer = NS(has_tool_calling=False, has_thinking=False, tool_parser=None,
                   detokenizer=NS(add_token=lambda token: None, finalize=lambda: None,
                                  last_segment="ok"))
    model = NS(model_type="qwen4_moe", args=NS(text=TEXT))
    args = NS(model=NS(model="model", adapter=None, draft=None), stop_words=[],
              max_tokens=128, logprobs=False, top_logprobs=0)
    provider = NS(load_default=lambda: None, model_key="model", request_key=lambda *a: "model",
                  load=lambda *a: (model, tokenizer), reset=lambda: None,
                  cli_args=NS(decode_concurrency=4, prompt_concurrency=4,
                              prefill_step_size=2048, prompt_cache_bytes=None,
                              kv_group_size=64, quantized_kv_start=0))
    ns = dict(mx=NS(default_stream=lambda device: None, default_device=lambda: None,
                    clear_cache=lambda: None), BatchGenerator=Batch,
              GenerationContext=lambda **kwargs: NS(**kwargs, _should_stop=False),
              Response=lambda *a: a, logging=logging, gc=gc, os=os, _LOGPROB_READ_FORCED=False,
              _make_sampler=lambda *a: None, _make_logits_processors=lambda *a: None,
              _format_top_logprobs=lambda *a: [], _Qwen4BatchBudget=budget)
    cls = extract(source, "ResponseGenerator",
                  {"_generate", "cli_args", "_fail_batch", "_effective_kv_bits", "_fetch_prompt_cache"}, ns)
    worker = cls()
    worker.model_provider, worker.prompt_cache = provider, lru
    worker._is_distributed = worker._stop = False
    worker._time_budget = [0]
    worker._is_batchable = lambda args: True
    worker._log_cache_stats = lambda: None
    worker._share_object = lambda uids: uids
    worker._make_state_machine = lambda *a: (None, None)

    def tokenize(tokenizer, task, args):
        tag, length = task
        starts.append(tag)
        tokens = [tag] * length
        return tokens, [tokens], ["user"], "normal"

    queues = [Queue() for _ in requests]
    pending = deque((q, (i + 1, length), args)
                    for i, (q, length) in enumerate(zip(queues, requests)))

    def next_request(timeout):
        if pending:
            return pending.popleft()
        if timeout is not None:
            worker._stop = True
        return None

    worker._tokenize = tokenize
    worker._next_request = next_request
    worker._generate()
    assert starts == list(range(1, len(requests) + 1))
    return [list(q.queue) for q in queues], widths, chunks


def test_matched_abba_under_simulated_allocation_pressure(sources, budget):
    for arm in (0, 1, 1, 0):
        responses, widths, chunks = run_worker(sources[arm], budget, [32768] * 4)
        if arm == 0:
            assert widths == [4]
            assert all(str(r[-1]) == "generation_failed" for r in responses)
        else:
            assert max(widths) == 2 and max(chunks) <= 256
            assert [r[-2][1] for r in responses] == [1, 2, 3, 4]
            assert all(r[-1] is None for r in responses)


def test_budget_keeps_detokenization_on_the_consumer(sources, budget):
    responses, _, _ = run_worker(sources[1], budget, [4096, 32768])
    for result in responses:
        assert result[0]._detokenizer is not None
        assert result[-2][0] == ""  # Worker queues token IDs, not decoded text.
        assert result[-1] is None


def test_queued_waves_survive_an_allocation_failure(sources, budget):
    lengths = [32768] * 4 + [4096, 32768, 16384, 4096] * 4
    responses, widths, chunks = run_worker(sources[1], budget, lengths, inject_oom=True)
    assert widths[0] == 2 and max(widths[1:]) == 1 and max(chunks) <= 256
    assert all(str(r[-1]) == "generation_failed" for r in responses[:2])
    assert [r[-2][1] for r in responses[2:]] == list(range(3, len(lengths) + 1))
    assert all(r[-1] is None for r in responses[2:])
