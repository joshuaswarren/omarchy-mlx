#!/usr/bin/env python3
"""Per-kernel dispatch census of Inkling-2-Mini decode steps.

usage: census.py MODEL_DIR STEPS
Generates 4 warm tokens, then STEPS tokens; the dispatch trace of the timed
tokens alone (MLX_OMARCHY_TRACE_DISPATCH lines on stderr, captured through
fd 2) is reduced to kernel -> dispatches per token. Run under
MLX_OMARCHY_CAPS_SIM=<profile> to see a device's folds on any Vulkan driver.
"""
import os
import re
import sys
import tempfile
from collections import Counter

MODEL, STEPS = sys.argv[1], int(sys.argv[2])

import mlx.core as mx  # noqa: E402
from pathlib import Path  # noqa: E402

from mlx_lm import stream_generate  # noqa: E402
from mlx_lm.utils import load_model, load_tokenizer  # noqa: E402

# The receipts' quant map (receipts/2026-12-06-m1-max-inkling-fold-plan-key):
# affine g64, nvfp4 g16 + global_scale experts on layers 0-19.
quant = {"group_size": 64, "bits": 4, "mode": "affine"}
for layer in range(20):
    for proj in ("gate_up_proj", "down_proj"):
        quant[f"model.language_model.layers.{layer}.mlp.experts.{proj}"] = {
            "group_size": 16, "bits": 4, "mode": "nvfp4", "global_scale": True}
model, _ = load_model(Path(MODEL), strict=False, model_config={"quantization": quant})
tk = load_tokenizer(MODEL)
# lavapipe (Mesa 22.3) caps a storage binding at 128 MiB; the 4-bit embedding
# and head weights are 224 MiB each. Both run on the CPU stream here: one
# gather and one matvec per token, which the census reports as absent.



def on_cpu(module):
    call = module.__call__

    class CpuWrapped(type(module)):
        def __call__(self, *args, **kwargs):
            with mx.stream(mx.cpu):
                out = call(*args, **kwargs)
            return out

    module.__class__ = CpuWrapped


if os.environ.get("CENSUS_CPU_EMBED"):
    on_cpu(model.model.language_model.embed_tokens)
    on_cpu(model.lm_head)
prompt = "The capital of France is"
for _ in stream_generate(model, tk, prompt=prompt, max_tokens=4):
    pass

trace = tempfile.NamedTemporaryFile(prefix="census-", suffix=".log", delete=False)
saved = os.dup(2)
os.dup2(trace.fileno(), 2)
marks = []
ids = []
try:
    for res in stream_generate(model, tk, prompt=prompt, max_tokens=STEPS + 1):
        os.write(2, b"[census] TOKEN\n")
        ids.append(res.token)
finally:
    os.dup2(saved, 2)

kernel = re.compile(rb"DISPATCH kernel=(\d+)")
names = re.compile(rb"kernel=(\d+) name=(\S+)")
per_token = []
current = Counter()
name_of = {}
for row in open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "kernel-names.txt")):
    k, _, v = row.partition(" ")
    name_of[int(k)] = v.strip()
with open(trace.name, "rb") as f:
    for line in f:
        if line.startswith(b"[census] TOKEN"):
            per_token.append(current)
            current = Counter()
            continue
        m = names.search(line)
        if m:
            name_of[int(m.group(1))] = m.group(2).decode()
        m = kernel.search(line)
        if m:
            current[int(m.group(1))] += 1
# Token 0 carries the prefill; the decode steps are the rest.
decode = per_token[1:]
total = Counter()
for c in decode:
    total.update(c)
n = len(decode)
print(f"trace={trace.name} decode_steps={n} ids={ids[:12]}")
print(f"dispatches/token={sum(total.values()) / max(n, 1):.1f}")
for k, v in total.most_common(60):
    print(f"{v / n:8.1f}  [{k:4d}] {name_of.get(k, '?')}")
