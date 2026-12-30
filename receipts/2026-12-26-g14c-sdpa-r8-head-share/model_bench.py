#!/usr/bin/env python3
"""Decode tok/s of one model with SPLIT_SHARE toggled in ABBA order, one process, one build.

usage: model_bench.py MODEL OUT.ndjson SHARE BLOCKS PROMPT_TOKENS[,...]
A leg prefills once, then times TOKENS greedy steps. Blocks alternate 1 S S 1 with a null block 1 1 1 1. Token IDs must match share 1.
"""
import json
import os
import statistics
import sys
import time

import mlx.core as mx
from mlx_lm import load
from mlx_lm.generate import generate_step

SHARE, TOKENS = "MLX_OMARCHY_SDPA_SPLIT_SHARE", 96
model_path, out_path, share, blocks = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4])
lengths = [int(n) for n in sys.argv[5].split(",")]
model, tokenizer = load(model_path)
text = "The quick brown fox jumps over the lazy dog near the riverbank while the morning sun rises over the hills. " * 400
ids = tokenizer.encode(text)


def leg(arm, prompt):
    os.environ[SHARE] = arm
    tokens, marks = [], []
    for token, _ in generate_step(mx.array(prompt), model, max_tokens=TOKENS + 1):
        tokens.append(int(token))
        marks.append(time.perf_counter())
    return TOKENS / (marks[-1] - marks[0]), tokens


with open(out_path, "w") as out:
    def log(**row):
        line = json.dumps(row)
        print(line, flush=True)
        out.write(line + "\n")

    log(event="start", mlx=mx.__version__, gpu=mx.device_info(mx.gpu), model=os.path.basename(model_path), tokens=TOKENS, share=share)
    for length in lengths:
        prompt = ids[:length]
        assert len(prompt) == length, len(ids)
        reference = leg("1", prompt)[1]
        leg(share, prompt)
        ratios = {"1": [], share: []}
        speeds = {"1": [], share: []}
        for block in range(blocks):
            for arm in ("1", share):
                legs = [leg(a, prompt) for a in ("1", arm, arm, "1")]
                assert all(tokens == reference for _, tokens in legs), f"token IDs differ at {length}"
                speeds[arm] += [legs[1][0], legs[2][0]]
                ratios[arm].append((legs[1][0] + legs[2][0]) / (legs[0][0] + legs[3][0]))
                log(event="block", prompt=length, block=block, arm=arm, tok_s=[round(s, 2) for s, _ in legs])
        for arm in ("1", share):
            log(event="summary", prompt=length, arm=arm, tok_s=round(statistics.median(speeds[arm]), 2),
                ratio=round(statistics.median(ratios[arm]), 4), worst=round(min(ratios[arm]), 4), best=round(max(ratios[arm]), 4),
                distinct_ids=len(set(reference)), ids="identical")
    log(event="done")
