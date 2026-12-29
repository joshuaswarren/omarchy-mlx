# Copyright © 2026 Joshua Warren / mlx-omarchy contributors.
# SPDX-License-Identifier: MIT
"""Stock MLX-LM batch prefill contract on the two fully patched pins."""

import pytest

from tests.test_apply_mlxlm_series import VERSIONS, _patched_mlx_lm, _run_patched


@pytest.mark.parametrize("version", VERSIONS)
def test_stock_batched_prefill_context(tmp_path, version):
    pkg = _patched_mlx_lm(tmp_path, version)
    _run_patched(r'''
import importlib
import os
import sys
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
from mlx_provenance import native_provenance, provenance_line

sys.path.insert(0, str(Path(sys.argv[1]).parent))
generate = importlib.import_module("mlx_lm.generate")
from mlx_lm.models.cache import ArraysCache, CacheList, KVCache, RotatingKVCache

mx.set_default_device(mx.cpu)
os.environ["MLX_OMARCHY_FENCE_CAP"] = "1"
provenance = native_provenance(upstream_cpu=True)
print(provenance_line(provenance), flush=True)
assert provenance["verified"] == "match", provenance

class Model(nn.Module):
    def __init__(self):
        super().__init__()
        self.calls = []

    def make_cache(self):
        return [KVCache(), KVCache(), ArraysCache(1)]

    def __call__(self, tokens, cache):
        self.calls.append(tokens.shape)
        # Two genuine attention caches exercise batched offsets and their
        # update/finalize paths. No actual model attention is needed here.
        kv = tokens[:, None, :, None].astype(mx.float32)
        for entry in cache[:2]:
            entry.update_and_fetch(kv, kv)
        cache[2][0] = kv[:, 0, -1, :]
        next_token = (tokens[:, -1:] * 3 + 1) % 128
        return mx.where(mx.arange(128) == next_token[..., None], 0.0, -10.0)

# G17C work cap and heap cap, with strictly host sizing.
generate._omarchy_prefill_headroom_bytes = lambda: 16 << 30
generate._omarchy_prefill_retained_layers = lambda model: 0
real_mx = generate.mx
class DeviceInfo:
    def __getattr__(self, name):
        return getattr(real_mx, name)

    def device_info(self):
        return {"device_name": "Apple M5 Max (G17C B1)"}

generate.mx = DeviceInfo()
chooser = generate._omarchy_prefill_step
assert chooser(None, 32768, 16 << 30, batch_size=4) == 64
assert chooser(None, 32768, 1 << 30, batch_size=4) == 16
assert chooser(None, 32768, None, batch_size=4) == 2048
assert chooser(129, 32768, 1, batch_size=4) == 129
calls = []

def observe(*args, **kwargs):
    calls.append((args[1], kwargs["batch_size"]))
    assert type(args[1]) is int
    return chooser(*args, **kwargs)

generate._omarchy_prefill_step = observe

# Every stream emits exactly 64 IDs; both the explicit-step control and a
# closed-form oracle must agree. Use a different input sequence per row.
prompts = [[(i + 11 * row) % 128 for i in range(32768)] for row in range(4)]

def run(step):
    model = Model()
    generator = generate.BatchGenerator(
        model, prefill_batch_size=4, completion_batch_size=4,
        max_tokens=64, prefill_step_size=step,
    )
    try:
        uids = generator.insert([p.copy() for p in prompts])
        ids = {uid: [] for uid in uids}
        finished = {}
        for _ in range(len(prompts[0]) + 64):
            _, responses = generator.next()
            for response in responses:
                ids[response.uid].append(response.token)
                if response.finish_reason:
                    finished[response.uid] = response.finish_reason
            if len(finished) == 4:
                break
        assert finished == dict.fromkeys(uids, "length"), finished
        return [ids[uid] for uid in uids], model.calls
    finally:
        generator.close()

auto, shapes = run(None)
assert calls[-1] == (32767, 4), calls  # final prompt token is decoded separately
assert sum(size for rows, size in shapes if rows == 4 and size > 1) >= 32767
assert max(size for rows, size in shapes if rows == 4) <= 64
assert auto == run(256)[0]
for prompt, ids in zip(prompts, auto):
    expected = prompt[-1]
    assert len(ids) == 64
    for token in ids:
        expected = (expected * 3 + 1) % 128
        assert token == expected

# Seed from an unmerged rotating cache with more absolute context than its
# storage window, even when BatchGenerator was not given all_tokens.
def rotating_prefix(size):
    c = RotatingKVCache(8)
    xs = mx.zeros((1, 1, size, 1))
    c.update_and_fetch(xs, xs)
    return [CacheList(ArraysCache(1), c)]

class CacheOnly(nn.Module):
    def __call__(self, tokens, cache):
        kv = tokens[:, None, :, None].astype(mx.float32)
        cache[0][1].update_and_fetch(kv, kv)

batch = generate.PromptProcessingBatch(
    CacheOnly(), [0, 1], [rotating_prefix(80), rotating_prefix(40)],
    prefill_step_size=None, samplers=[None, None], logits_processors=[[], []],
)
batch.extend(generate.PromptProcessingBatch(
    batch.model, [2, 3], [rotating_prefix(120), rotating_prefix(20)],
    prefill_step_size=None, samplers=[None, None], logits_processors=[[], []],
))
batch.prompt([[1, 2, 3], [1], [1, 2], [1]])
assert calls[-1] == (123, 4), calls[-1]
subset = batch.split([0, 1])
subset.prompt([[1], [1]])
assert calls[-1] == (84, 2), calls[-1]
batch.prompt([[1], [1]])
assert calls[-1] == (123, 2), calls[-1]

# The omitted CLI step must be converted before the real draft-model branch
# dispatches to the speculative generator. Explicit values must pass through.
class Tok:
    eos_token_id = 0
    bos_token = None
    chat_template = None
    clean_up_tokenization_spaces = False

    def decode(self, ids, **kwargs):
        return "x" * len(ids)

    def encode(self, text, **kwargs):
        return [1] * len(text)

    def get_vocab(self):
        return {"x": 1}

    def apply_chat_template(self, *args, **kwargs):
        raise AssertionError("token IDs do not need a chat template")

draft_steps = []

def speculative_stub(*args, **kwargs):
    draft_steps.append(kwargs["prefill_step_size"])
    yield 1, mx.zeros((128,)), False

generate.speculative_generate_step = speculative_stub
for requested in (None, 127):
    result = list(generate.stream_generate(
        Model(), Tok(), [1, 2], max_tokens=1, draft_model=Model(),
        prefill_step_size=requested,
    ))
    assert result[-1].token == 1
assert draft_steps == [2048, 127]
''', pkg)
