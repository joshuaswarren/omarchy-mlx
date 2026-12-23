#!/usr/bin/env python3
"""Steady-state greedy decode of one model (--repo, default Inkling-2-Mini-4bit): time per token after an evaluated
prefill, the greedy token digest, and (--trace) the kernels one decode token dispatches.

Timing runs mlx_lm's generate_step, which evaluates the cache after prefill and pipelines
decode steps, so the first-token cache grow and the prefill's deferred work stay out of
the measured window (the first --warm intervals are dropped). Each --ab NAME=VALUE adds an
arm that sets one variable; arm A sets none. Arms alternate inside one process, in an order
that rotates every round. Every arm must produce the same tokens as arm A.
"""

import argparse
import collections
import gc
import hashlib
import itertools
import json
import os
import re
import statistics
import subprocess
import sys
import time
from pathlib import Path

import mlx.core as mx
import mlx_lm.utils
from mlx_lm import load
from mlx_lm.generate import generate_step
from mlx_lm.models.cache import make_prompt_cache

mlx_lm.utils.MODEL_REMAPPING.setdefault("inkling2_loop", "inkling2")
REPO = "mlx-community/Inkling-2-Mini-4bit"
PROMPTS = {
    "chat": "Explain why a looped transformer can reuse its core layers on every pass.",
    "code": "Write a Python function that merges two sorted lists without using sort().",
    "eng": "Describe how a grouped quantized matrix-vector kernel should lay out its "
           "scales and biases for coalesced loads on a unified-memory GPU.",
}
DISPATCH = re.compile(r"DISPATCH kernel=(\d+) count=\d+ gx=(\d+) gy=(\d+) gz=(\d+)")

PROVENANCE = Path(__file__).resolve().parents[2] / "scripts" / "mlx_provenance.py"


def require_provenance(path):
    """The loaded wheel's provenance line; exits unless its binaries match the RECORD."""
    if not Path(path).is_file():
        sys.exit(f"no provenance script at {path}: pass --provenance PATH")
    sys.path.insert(0, str(Path(path).resolve().parent))
    from mlx_provenance import require_match
    return require_match()


def prompt_ids(tok, text):
    return tok.apply_chat_template([{"role": "user", "content": text}], add_generation_prompt=True)


def timed_run(model, ids, tokens, warm):
    stamps, out = [], []
    for token, _ in generate_step(mx.array(ids), model, max_tokens=tokens):
        stamps.append(time.perf_counter())
        out.append(int(token))
    gaps = [b - a for a, b in itertools.pairwise(stamps)][warm:]
    digest = hashlib.sha256(json.dumps(out).encode()).hexdigest()[:16]
    return statistics.median(gaps) * 1e3, digest


def trace_child(ids, warm, count, repo):
    """Synchronous decode; markers on stderr bracket `count` decode tokens."""
    model, _ = load(repo)
    cache = make_prompt_cache(model)
    logits = model(mx.array(ids)[None], cache=cache)
    y = mx.argmax(logits[:, -1, :], axis=-1)
    mx.eval(y, [c.state for c in cache])
    for i in range(warm + count):
        if i == warm:
            print("MARK-DECODE-START", file=sys.stderr, flush=True)
        y = mx.argmax(model(y[None], cache=cache)[:, -1, :], axis=-1)
        mx.eval(y)
    print("MARK-DECODE-END", file=sys.stderr, flush=True)


def marked_window(r, start, end):
    """The stderr between a child's markers; exits unless the child exited 0 and wrote
    both markers in order."""
    i, j = r.stderr.find(start), r.stderr.find(end)
    if r.returncode != 0 or i < 0 or j < i:
        sys.exit(f"trace child failed: rc={r.returncode} {start}@{i} {end}@{j}\n{r.stderr[-800:]}")
    return r.stderr[i + len(start):j]


def trace(arm_env, ids, warm, count, repo):
    env = dict(os.environ, MLX_OMARCHY_TRACE_DISPATCH="1", **arm_env)
    try:
        r = subprocess.run([sys.executable, __file__, "--trace-child", "--warm", str(warm),
                            "--count", str(count), "--ids", json.dumps(ids), "--repo", repo],
                           env=env, capture_output=True, text=True, timeout=300, check=False)
    except subprocess.TimeoutExpired as e:
        tail = e.stderr.decode(errors="replace") if isinstance(e.stderr, bytes) else (e.stderr or "")
        sys.exit(f"trace child timed out after 300 s; stderr tail:\n{tail[-1500:]}")
    window = marked_window(r, "MARK-DECODE-START", "MARK-DECODE-END")
    kernels = collections.Counter(int(m.group(1)) for m in DISPATCH.finditer(window))
    if not kernels:
        sys.exit("trace window holds no dispatches")
    return kernels, window.count("[rtmod] SUBMIT t=")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", default=REPO)
    ap.add_argument("--rounds", type=int, default=6)
    ap.add_argument("--tokens", type=int, default=64)
    ap.add_argument("--warm", type=int, default=8)
    ap.add_argument("--ab", action="append", default=[], metavar="NAME=VALUE")
    ap.add_argument("--allow-token-change", action="append", default=[], metavar="ARM",
                    help="an arm expected to emit other tokens than arm A; any other mismatch exits 1")
    ap.add_argument("--trace", action="store_true", help="also count dispatches per token per arm")
    ap.add_argument("--trace-only", action="store_true",
                    help="count dispatches per token in a lone trace process and time nothing")
    ap.add_argument("--provenance", metavar="PATH", default=str(PROVENANCE),
                    help="scripts/mlx_provenance.py; no measurement without verified=match")
    ap.add_argument("--trace-child", action="store_true", help=argparse.SUPPRESS)
    ap.add_argument("--count", type=int, default=16, help=argparse.SUPPRESS)
    ap.add_argument("--ids", default="[]", help=argparse.SUPPRESS)
    args = ap.parse_args()
    if args.trace_child:
        trace_child(json.loads(args.ids), args.warm, args.count, args.repo)
        return
    if args.trace_only:
        print(require_provenance(args.provenance), flush=True)
        ids = prompt_ids(load(args.repo, lazy=True)[1], PROMPTS["chat"])
        kernels, submits = trace({}, ids, args.warm, 16, args.repo)
        total = sum(kernels.values())
        print(f"trace arm A: {total / 16:.1f} dispatches, {submits / 16:.2f} submissions per decode token")
        for kid, n in kernels.most_common(40):
            print(f"  kernel {kid}: {n / 16:.2f} per token")
        return

    arms = {"A": {}}
    for i, spec in enumerate(args.ab):
        arms[chr(ord("B") + i)] = dict(pair.split("=", 1) for pair in spec.split(","))
    names = sorted({n for env in arms.values() for n in env})
    print(require_provenance(args.provenance), flush=True)
    print(json.dumps({"mlx": mx.__version__, "mlx_lm": mlx_lm.utils.__file__, "repo": args.repo, "arms": arms,
                      "tokens": args.tokens, "warm": args.warm, "rounds": args.rounds, "prompts": list(PROMPTS)}),
          flush=True)
    model, tok = load(args.repo)
    ids = {p: prompt_ids(tok, text) for p, text in PROMPTS.items()}
    order = list(arms)
    ms = collections.defaultdict(list)
    digests = collections.defaultdict(set)
    for rnd in range(args.rounds + 1):  # round 0 warms every arm and is not scored
        for arm in order[rnd % len(order):] + order[:rnd % len(order)]:
            for n in names:
                os.environ.pop(n, None)
            os.environ.update(arms[arm])
            for p in PROMPTS:
                t, digest = timed_run(model, ids[p], args.tokens, args.warm)
                digests[(arm, p)].add(digest)
                if rnd:
                    ms[(arm, p)].append(t)
                    print(json.dumps({"round": rnd, "arm": arm, "prompt": p,
                                      "ms_per_token": round(t, 3), "digest": digest}), flush=True)
    for n in names:
        os.environ.pop(n, None)
    print("prompt | arm | median ms/token | B/A | tokens match arm A")
    mismatch = []
    for p in PROMPTS:
        base = statistics.median(ms[("A", p)])
        for arm in arms:
            m = statistics.median(ms[(arm, p)])
            same = digests[(arm, p)] == digests[("A", p)] and len(digests[(arm, p)]) == 1
            print(f"{p} | {arm} | {m:.3f} | {m / base:.4f} | {same}")
            if not same and arm not in args.allow_token_change:
                mismatch.append(f"{arm}/{p}")
    if args.trace:
        # The trace child loads its own copy of the model; two copies of Inkling-2-Mini exhausted the M1 Max's
        # device memory once (vkAllocateMemory VK_ERROR_OUT_OF_DEVICE_MEMORY in the child).
        del model
        gc.collect()
        mx.clear_cache()
        for arm, env in arms.items():
            kernels, submits = trace(env, ids["chat"], args.warm, 16, args.repo)
            total = sum(kernels.values())
            print(f"trace arm {arm}: {total / 16:.1f} dispatches, {submits / 16:.2f} submissions per decode token")
            for kid, n in kernels.most_common(40):
                print(f"  kernel {kid}: {n / 16:.2f} per token")
    if mismatch:
        print(f"token mismatch against arm A: {' '.join(mismatch)}", flush=True)
        sys.exit(1)


if __name__ == "__main__":
    main()
