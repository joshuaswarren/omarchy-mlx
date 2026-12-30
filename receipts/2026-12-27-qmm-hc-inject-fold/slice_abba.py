#!/usr/bin/env python3
"""Qwen4-35B-A3B decode slice, projection + HcInject fold off (A) and on (B), one process and one wheel.

Slice: the first layers whose shards are in the cache (real 4-bit weights), the real embedding and lm_head. The n-gram
embedding layer is left out (its tables are 5 GB) and the final stream mixer, whose shard is missing, takes the weights
of the last kept layer's MLP mixer. The text is therefore meaningless; the per-layer graph, shapes, dtypes and kernels
are the model's. MLX_OMARCHY_QMM_HC_INJECT is read again at every eval, so a block A B B A switches only the fold.
Null blocks A A' A' A measure the noise the same way. Any id or logits difference fails the run.
"""
import argparse
import copy
import hashlib
import json
import math
import os
import statistics as st
import sys
import time
from pathlib import Path

FLAG = "MLX_OMARCHY_QMM_HC_INJECT"
os.environ[FLAG] = "0"

import mlx.core as mx
import numpy as np
from mlx.utils import tree_flatten
from mlx_lm.generate import generate_step
from mlx_lm.models.cache import make_prompt_cache
from mlx_lm.utils import load_model

ap = argparse.ArgumentParser()
ap.add_argument("--model", required=True)
ap.add_argument("--layers", type=int, default=7)
ap.add_argument("--prompt-tokens", type=int, default=128)
ap.add_argument("--tokens", type=int, default=96)
ap.add_argument("--skip", type=int, default=16)
ap.add_argument("--blocks", type=int, default=24)
ap.add_argument("--null-blocks", type=int, default=12)
ap.add_argument("--json", required=True)
ap.add_argument("--one-arm", choices=("A", "B"), help="one generation with this arm, then exit")
ap.add_argument("--parity-only", action="store_true", help="ids and raw logits of both arms, then exit")
ap.add_argument("--dry-load", action="store_true", help="build the slice lazily, evaluate nothing, exit")
args = ap.parse_args()
if args.dry_load:
    mx.set_default_device(mx.cpu)


def arm(name):
    os.environ[FLAG] = "1" if name == "B" else "0"


def load():
    src = Path(args.model)
    cfg = json.loads((src / "config.json").read_text())
    text = dict(cfg["text_config"])
    text["num_hidden_layers"] = args.layers
    text["layer_types"] = text["layer_types"][: args.layers]
    text["ple_layer_ids"] = []
    work = Path(args.json).parent / "slice"
    work.mkdir(parents=True, exist_ok=True)
    (work / "config.json").write_text(json.dumps({**cfg, "text_config": text}))
    for f in src.glob("*.safetensors"):
        link = work / f.name
        if f.exists() and not link.exists():
            link.symlink_to(f.resolve())
    model, _ = load_model(work, lazy=True, strict=False)
    have = set()
    for f in work.glob("*.safetensors"):
        have |= set(mx.load(str(f)))
    missing = [k for k, _ in tree_flatten(model.parameters()) if k not in have]
    mix = "model.hyper_connection_mixer."
    other = [k for k in missing if not k.startswith(mix)]
    assert not other, ("weights missing outside the final mixer", other[:8])
    # Its shard is missing, so load_model left the mixer unquantized: give it the donor's quantized modules, with the
    # donor's extra inject rows cut off.
    donor, own = model.model.layers[-1].mlp_hyper_connection, model.model.hyper_connection_mixer
    own.hc_norm = donor.hc_norm
    own.input_mix_weight_up = donor.input_mix_weight_up
    down, rows = copy.copy(donor.input_mix_weight_down), own.input_mix_weight_down.weight.shape[0]
    for k in ("weight", "scales", "biases"):
        down[k] = donor.input_mix_weight_down[k][:rows]
    own.input_mix_weight_down = down
    assert donor.input_mix_weight_down.weight.shape[0] == rows + model.model.hc, "donor changed"
    left = [k for k, _ in tree_flatten(model.parameters()) if k not in have and not k.startswith(mix)]
    assert not left, left[:8]
    if args.dry_load:
        for k, v in tree_flatten(own.parameters()):
            print(k, v.shape, v.dtype)
        print("layers", len(model.layers), "GB", round(sum(v.nbytes for _, v in tree_flatten(model.parameters())) / 1e9, 2))
        sys.exit(0)
    mx.eval(model.parameters())
    return model, text["layer_types"]


model, kinds = load()
print("mlx", mx.__version__, mx.__file__)
print("device", mx.device_info().get("device_name"), "layers", "".join(k[0] for k in kinds), "active GB",
      round(mx.get_active_memory() / 1e9, 2))
rng = np.random.default_rng(7)
prompt = mx.array(rng.integers(1000, 100000, args.prompt_tokens).astype(np.uint32))


def leg(name, n):
    arm(name)
    out, stamps = [], []
    for token, _ in generate_step(prompt, model, max_tokens=n):
        stamps.append(time.perf_counter_ns())
        out.append(int(token))
    mx.synchronize()
    return out, [(b - a) / 1e6 for a, b in zip(stamps, stamps[1:])]


def raw_logits(name, forced):
    arm(name)
    cache = make_prompt_cache(model)
    x, rows = prompt[None], []
    for t in forced:
        y = model(x, cache=cache)[0, -1]
        mx.eval(y)
        rows.append(np.array(mx.view(y, mx.uint16 if y.dtype == mx.bfloat16 else mx.uint32)))
        x = mx.array([[t]])
    return rows


if args.one_arm:
    out, _ = leg(args.one_arm, args.tokens)
    print("ids", hashlib.sha256(json.dumps(out).encode()).hexdigest()[:16])
    sys.exit(0)

ref, _ = leg("A", args.tokens)
leg("B", args.tokens)
a, b = raw_logits("A", ref[:48]), raw_logits("B", ref[:48])
words = sum(r.size for r in a)
diff = sum(int((p != q).sum()) for p, q in zip(a, b))
print(f"LOGITS {diff} of {words} raw words differ over 48 steps; {len(set(ref))} different ids in {len(ref)}; "
      f"sha {hashlib.sha256(b''.join(r.tobytes() for r in a)).hexdigest()[:16]}")

if args.parity_only:
    again = leg("B", args.tokens)[0]
    print("IDS", "identical" if again == ref else "MISMATCH")
    sys.exit(1 if diff or again != ref else 0)

legs, bad = [], 0
deltas = {"test": [], "null": []}
base = []


def block(kind, order):
    global bad
    ms = []
    for name in order:
        out, steps = leg(name, args.tokens)
        bad += out != ref
        ms.append(st.fmean(steps[args.skip:]))
        legs.append({"kind": kind, "arm": name, "mean_ms": ms[-1], "median_ms": st.median(steps[args.skip:]),
                     "ids_ok": out == ref})
    # Percent change of ms/token, second arm against first, over the whole block: drift cancels in A B B A.
    first, second = ms[0] + ms[3], ms[1] + ms[2]
    deltas[kind].append(100 * (second / first - 1))
    if kind == "test":
        base.extend((ms[0], ms[3]))


for i in range(max(args.blocks, args.null_blocks)):
    if i < args.blocks:
        block("test", "ABBA")
    if i < args.null_blocks:
        block("null", "AAAA")


def interval(v):
    boot = np.random.default_rng(1).choice(v, (20000, len(v))).mean(1)
    return float(np.mean(v)), float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))


res = {"mlx": mx.__version__, "layers": kinds, "deltas_pct_ms": deltas, "legs": legs, "logit_words": words,
       "logit_diff": diff, "ids": hashlib.sha256(json.dumps(ref).encode()).hexdigest()}
print(f"BASE {st.median(base):.4f} ms/token for the slice")
for kind, v in deltas.items():
    m, lo, hi = interval(v)
    res[kind] = [m, lo, hi]
    print(f"{kind.upper():4s} blocks {len(v)} ms/token change mean {m:+.3f}% 95% [{lo:+.3f}, {hi:+.3f}] "
          f"median {st.median(v):+.3f}% faster {sum(x < 0 for x in v)}/{len(v)}")
print("IDS", "identical in every leg" if not bad else f"MISMATCH in {bad} legs", res["ids"][:16])
Path(args.json).write_text(json.dumps(res))
sys.exit(1 if bad or diff else 0)
