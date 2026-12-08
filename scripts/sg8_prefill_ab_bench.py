#!/usr/bin/env python3
"""Time one G14C Qwen3-4B prefill leg and record 16 greedy token IDs."""

import argparse
import hashlib
import json
import os
from importlib.metadata import version
from pathlib import Path
from time import perf_counter_ns

import mlx.core as mx
from mlx_lm import load
from mlx_lm.models.cache import make_prompt_cache


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('rows', type=int, choices=(2048, 4096))
    parser.add_argument('model_snapshot', type=Path)
    args = parser.parse_args()
    mode = os.environ['MLX_OMARCHY_FUSED_QMM_PREFILL_SWIGLU']
    if mode not in {'0', '1'}:
        raise ValueError('Set MLX_OMARCHY_FUSED_QMM_PREFILL_SWIGLU to 0 or 1')
    mx.set_default_device(mx.gpu)
    device = mx.device_info()['device_name']
    if device != 'Apple M2 Max (G14C B1)':
        raise RuntimeError(f'Expected G14C B1, got {device}')
    model, tokenizer = load(str(args.model_snapshot))[:2]
    seed = tokenizer.encode('The history of France begins in antiquity.')
    prompt_ids = (seed * ((args.rows + len(seed) - 1) // len(seed)))[:args.rows]
    prompt = mx.array(prompt_ids)[None, :]
    mx.eval(prompt)

    def prefill():
        cache = make_prompt_cache(model)
        mx.synchronize()
        start = perf_counter_ns()
        logits = model(prompt, cache=cache)
        mx.eval(logits)
        mx.synchronize()
        elapsed = perf_counter_ns() - start
        if elapsed <= 0 or any(layer.offset != args.rows for layer in cache):
            raise RuntimeError('Invalid prefill timing or KV cache length')
        return elapsed, mx.argmax(logits[0, -1]).item(), cache

    _, first, cache = prefill()
    samples = []
    for _ in range(3):
        elapsed, token, cache = prefill()
        if token != first:
            raise RuntimeError('Greedy token changed between fresh prefill caches')
        samples.append(elapsed)
    ids = [first]
    for _ in range(15):
        logits = model(mx.array([[ids[-1]]]), cache=cache)
        ids.append(mx.argmax(logits[0, -1]).item())
    if any(layer.offset != args.rows + 15 for layer in cache):
        raise RuntimeError('Invalid KV cache length after greedy continuation')
    print(json.dumps({
        'mode': mode, 'wheel': version('mlx-omarchy'), 'mlx_lm': version('mlx-lm'),
        'prompt_tokens': args.rows, 'model_snapshot': args.model_snapshot.name,
        'elapsed_ns': samples, 'output_ids': ids, 'device': device,
        'input_sha256': hashlib.sha256(','.join(map(str, prompt_ids)).encode()).hexdigest(),
    }))


if __name__ == '__main__':
    main()
