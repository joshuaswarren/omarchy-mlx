"""In-process A/B of the Inkling message-gate weight layout.

gate_ab.py MODEL TOKENS CYCLES

Arm "view" is what the loader gives today (transposed views). Arm "dense" is the same values made
row-contiguous once. Everything else (process, wheel, prompt, other weights) is the same.
"""
import hashlib
import importlib.metadata
import json
import statistics
import sys
import time
from pathlib import Path

import mlx.core as mx
from mlx.utils import tree_flatten
from mlx_lm import load
from mlx_lm.generate import stream_generate
from mlx_lm.sample_utils import make_sampler

path, tokens, cycles = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
lib = next(Path(mx.__file__).parent.rglob("libmlx.so"))
print(json.dumps({"wheel": importlib.metadata.version("mlx-omarchy"),
                  "lib": hashlib.sha256(lib.read_bytes()).hexdigest()[:12]}), flush=True)
model, tok = load(path)
prompt = tok.encode("the quick brown fox jumps over the lazy dog near the riverbank "
                    "while the morning sun rises over the hills and the birds sing " * 20)
sampler = make_sampler(temp=0.0)


def dense(a):
    v = memoryview(a)
    want, acc = [], v.itemsize
    for n in reversed(v.shape):
        want.insert(0, acc)
        acc *= n
    return all(n == 1 or s == w for n, s, w in zip(v.shape, v.strides, want))


bad = [(k, tuple(a.shape), str(a.dtype)) for k, a in tree_flatten(model.parameters()) if not dense(a)]
print(json.dumps({"params_not_dense": len(bad), "suffixes": sorted({k.rsplit(".", 2)[1] for k, _, _ in bad}),
                  "shapes": sorted({f"{s} {d}" for _, s, d in bad}), "bytes": sum(
                      dict(tree_flatten(model.parameters()))[k].nbytes for k, _, _ in bad)}), flush=True)

GATES = ("message_gate_proj", "forget_gate_proj")
mods = [(k, m) for k, m in model.named_modules() if k.rsplit(".", 1)[-1] in GATES]
view = [m.weight for _, m in mods]
flat = [mx.contiguous(w) for w in view]
mx.eval(flat)
print(json.dumps({"modules": len(mods), "view_dense": sum(map(dense, view)), "dense_dense": sum(map(dense, flat)),
                  "same_values": all(mx.array_equal(a, b).item() for a, b in zip(view, flat))}), flush=True)


def arm(name):
    for (_, m), w in zip(mods, view if name == "view" else flat):
        m.weight = w


def run(name, n, logits=False):
    arm(name)
    ids, times, dig = [], [], hashlib.sha256()
    start = time.perf_counter()
    for r in stream_generate(model, tok, prompt, max_tokens=n, sampler=sampler):
        times.append(time.perf_counter())
        ids.append(int(r.token))
        if logits:
            dig.update(bytes(memoryview(mx.contiguous(r.logprobs.astype(mx.float32)))))
    gaps = [b - a for a, b in zip(times, times[1:])]
    out = {"arm": name, "ids": hashlib.sha256(repr(ids).encode()).hexdigest()[:16], "tokens": len(ids)}
    if logits:
        out["logprobs_sha"] = dig.hexdigest()[:16]
    else:
        out |= {"prefill_s": round(times[0] - start, 4), "tok_s": round(len(gaps) / sum(gaps), 3),
                "median_ms": round(1000 * statistics.median(gaps), 3)}
    print(json.dumps(out), flush=True)
    return out


for name in ("view", "dense"):
    run(name, 8)
rows = [run(a, tokens) for _ in range(cycles) for a in ("view", "dense", "dense", "view")]
par = [run(a, 64, logits=True) for a in ("view", "dense", "view")]
med = {a: statistics.median(r["tok_s"] for r in rows if r["arm"] == a) for a in ("view", "dense")}
pre = {a: statistics.median(r["prefill_s"] for r in rows if r["arm"] == a) for a in ("view", "dense")}
print(json.dumps({"median_tok_s": med, "decode_gain_pct": round(100 * (med["dense"] / med["view"] - 1), 2),
                  "median_prefill_s": pre, "ids_equal": len({r["ids"] for r in rows}) == 1,
                  "logprobs_equal": len({r["logprobs_sha"] for r in par}) == 1}), flush=True)
