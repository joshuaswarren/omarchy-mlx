import concurrent.futures as cf
import hashlib
import json
import os
from pathlib import Path
import sys
import threading
import time
from types import SimpleNamespace

sys.path.insert(0, sys.argv[1])
import mlx.core as mx
import mlx_lm.server as sm
from mlx_lm.models.cache import KVCache
from mlx_lm.tokenizer_utils import NaiveStreamingDetokenizer, TokenizerWrapper
from tokenizers import Tokenizer, models, pre_tokenizers, decoders
from transformers import PreTrainedTokenizerFast

N = int(sys.argv[2])
WIDTH = int(sys.argv[3])
TRACE = bool(os.environ.get('TRACE_DETOK'))
if os.environ.get("PK03_GPU") == "1":
    assert mx.default_device() == mx.gpu, mx.default_device()
MODEL_TIMES = []

# An in-process model fixture that emits x, y, z, x, ... or emits EOS
# immediately for the special prompt. It still takes the real MLX batch
# sampling, logprob, KV, progress, queue and stop paths.
class Model:
    layers = [None]

    def __call__(self, inputs, cache):
        if inputs.shape[1] == 1:
            MODEL_TIMES.append(time.thread_time_ns())
        kv = inputs[:, None, :, None].astype(mx.float32)
        cache[0].update_and_fetch(kv, kv)
        following = mx.where(inputs == 4, 5, (inputs % 3) + 1)
        return -mx.abs(following[..., None] - mx.arange(6)).astype(mx.float32)


class Trace(NaiveStreamingDetokenizer):
    def add_token(self, token):
        if TRACE:
            owners.add(threading.get_ident())
        super().add_token(token)


owners = set()
raw = Tokenizer(models.WordLevel({'<unk>': 0, 'x': 1, 'y': 2, 'z': 3, 'STOP': 4, '<eos>': 5}, unk_token='<unk>'))
raw.pre_tokenizer = pre_tokenizers.Whitespace()
raw.decoder = decoders.Fuse()
fast = PreTrainedTokenizerFast(tokenizer_object=raw, unk_token='<unk>', eos_token='<eos>')
tok = TokenizerWrapper(fast, Trace, eos_token_ids={5})
model = Model()


class Provider:
    tokenizer = tok
    is_batchable = True
    model_key = ('test', None, None)
    cli_args = SimpleNamespace(prompt_cache_bytes=None, decode_concurrency=WIDTH,
                               prompt_concurrency=WIDTH, prefill_step_size=4096, kv_bits=None)

    def request_key(self, *_):
        return self.model_key

    def load_default(self):
        pass

    def load(self, *_):
        return model, tok

    def reset(self):
        pass


rg = sm.ResponseGenerator(Provider(), sm.LRUPromptCache(max_size=0))


def request(group, idx, testing=False):
    prompt = ('x ' * (4094 if N > 32 else 1)) + ('STOP' if testing and idx == 0 else 'x')
    args = sm.GenerationArguments(
        model=sm.ModelDescription('test', 'default_model', None),
        sampling=sm.SamplingArguments(temperature=0, top_p=1, top_k=0, min_p=0,
                                      xtc_probability=0, xtc_threshold=0.1),
        logits=sm.LogitsProcessorArguments(logit_bias=None, repetition_penalty=0,
                                           repetition_context_size=20, presence_penalty=0,
                                           presence_context_size=20, frequency_penalty=0,
                                           frequency_context_size=20),
        stop_words=[], max_tokens=N, num_draft_tokens=0, logprobs=testing,
        top_logprobs=1 if testing else 0, seed=None, chat_template_kwargs=None,
    )
    request = sm.CompletionRequest('text', prompt, None, None, None)
    progress = []
    gate.wait()
    ctx, stream = rg.generate(request, args, lambda *p: progress.append(p))
    out = [(v.token, v.text, v.finish_reason, v.logprob, v.top_tokens) for v in stream]
    return out, progress


try:
    with cf.ThreadPoolExecutor(WIDTH) as clients:
        sums = []
        worker = []
        timing = []
        for rep in range(5 if N > 32 else 1):
            gate = threading.Barrier(WIDTH)
            MODEL_TIMES.clear()
            begin = time.perf_counter()
            result = [f.result(timeout=60) for f in [clients.submit(request, rep, i, N <= 32) for i in range(WIDTH)]]
            timing.append(time.perf_counter() - begin)
            worker.append((MODEL_TIMES[-1] - MODEL_TIMES[0]) / 1e9)
            sums.append(hashlib.sha256(json.dumps(result, sort_keys=True).encode()).hexdigest())
        server_thread = rg._generation_thread.ident
        out = dict(timing=timing, worker=worker, hashes=sums, detok_on_server=server_thread in owners, consumer_count=len(owners - {server_thread}), device=str(mx.default_device()))
        if N <= 32:
            out['result'] = result
        print(json.dumps(out))
finally:
    rg.stop_and_join()
