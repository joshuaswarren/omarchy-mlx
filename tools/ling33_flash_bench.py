#!/usr/bin/env python3
"""Time a weight-free Ling hybrid (7 KDA + 1 CSA), not the 560B checkpoint."""

import argparse
import json
import statistics
import time

import mlx.core as mx

from omarchy_mlx.ling33 import Model, ModelArgs


def make_model():
    args = ModelArgs(
        num_hidden_layers=8, layer_group_size=(1,) * 7 + (0,),
        hidden_size=128, intermediate_size=256, vocab_size=256,
        num_attention_heads=2, head_dim=128, q_lora_rank=64, kv_lora_rank=64,
        qk_nope_head_dim=64, qk_rope_head_dim=32, qk_head_dim=96, v_head_dim=64,
        index_n_heads=4, index_head_dim=64, index_compress_ratio=4, index_topk=128,
        first_k_dense_replace=2, num_experts=8, num_experts_per_tok=2,
        n_group=2, topk_group=1, moe_intermediate_size=64,
        moe_shared_expert_intermediate_size=64,
    )
    model = Model(args)
    model.eval()
    return model


def measure(model, prefix, steps, repeats, chunk):
    prompt = (mx.arange(prefix)[None, :] % model.args.vocab_size).astype(mx.int32)
    next_tokens = (mx.arange(steps)[None, :] % model.args.vocab_size).astype(mx.int32)
    prompt_parts = [prompt[:, start : start + chunk] for start in range(0, prefix, chunk)]
    decode_tokens = [next_tokens[:, i : i + 1] for i in range(steps)]
    mx.eval(prompt_parts, decode_tokens)
    prefill, decode = [], []
    for i in range(repeats + 1):
        cache = model.make_cache()
        begin = time.perf_counter()
        for block in prompt_parts:
            mx.eval(model(block, cache=cache))
        split = time.perf_counter()
        for token in decode_tokens:
            mx.eval(model(token, cache=cache))
        end = time.perf_counter()
        if i:
            prefill.append(split - begin)
            decode.append(end - split)
    return {
        "prefix_tokens": prefix,
        "decode_steps": steps,
        "samples": repeats,
        "prefill_tok_s": prefix / statistics.median(prefill),
        "decode_tok_s": steps / statistics.median(decode),
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--prefix", type=int, nargs="+", default=[64, 512, 4096])
    p.add_argument("--steps", type=int, default=16)
    p.add_argument("--repeats", type=int, default=5)
    p.add_argument("--chunk", type=int, default=256)
    p.add_argument("--device", choices=("gpu", "cpu"), default="gpu")
    args = p.parse_args()
    if min(*args.prefix, args.steps, args.repeats, args.chunk) < 1:
        p.error("prefix, chunk, steps and repeats must be positive")
    mx.set_default_device(mx.gpu if args.device == "gpu" else mx.cpu)
    mx.random.seed(387)
    model = make_model()
    if args.device == "gpu":
        model.set_dtype(mx.bfloat16)
    mx.eval(model.parameters())
    for prefix in args.prefix:
        result = measure(model, prefix, args.steps, args.repeats, args.chunk)
        print(json.dumps({"fixture": "Ling KDA/CSA 7:1", "device": args.device, **result}), flush=True)


if __name__ == "__main__":
    main()
