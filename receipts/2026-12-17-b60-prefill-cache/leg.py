import hashlib
import json
import sys
import time

import defer_tokens_guard
from prefill_bench import SEED

defer_tokens_guard.pin_defer_tokens()
import mlx.core as mx
import numpy as np
from mlx.utils import tree_flatten
from mlx_lm.generate import _omarchy_prefill_keep_cache, stream_generate
from mlx_lm.models.cache import make_prompt_cache
from mlx_lm.utils import load


def digest(tensors):
    h = hashlib.sha256()
    for name, x in tree_flatten(tensors):
        if isinstance(x, mx.array):
            h.update(str((name, x.shape, x.dtype)).encode())
            h.update(np.asarray(x.view(mx.uint8)).tobytes())
    return h.hexdigest()


arm = sys.argv[1]
model, tok = load(sys.argv[2])
seed = tok.encode(SEED, add_special_tokens=False)
tok.eos_token_ids = set()
device = mx.device_info()['device_name']
assert 'Pro B60' in device and _omarchy_prefill_keep_cache(2) == (arm == 'A')
assert not _omarchy_prefill_keep_cache(1)
for n in map(int, sys.argv[3:]):
    prompt = mx.array((seed * (n // len(seed) + 1))[:n])
    mx.random.seed(0)
    list(stream_generate(model, tok, prompt, max_tokens=2))
    cache = make_prompt_cache(model)
    ids, scores = [], []
    start = time.monotonic_ns()
    for row in stream_generate(model, tok, prompt, max_tokens=16, prompt_cache=cache):
        if not ids:
            ns = time.monotonic_ns() - start
        ids.append(int(row.token))
        scores.append(row.logprobs)
    assert len(ids) == 16 and all(isinstance(x, mx.array) for x in scores)
    states = [x.state for x in cache]
    assert sum(isinstance(x, mx.array) for _, x in tree_flatten(states)) == 64
    print(json.dumps(dict(arm=arm, n=n, device=device, ttft_ns=ns,
                          ids=hashlib.sha256(json.dumps(ids).encode()).hexdigest(),
                          scores=digest(scores), cache=digest(states))), flush=True)
    del cache, states, scores
