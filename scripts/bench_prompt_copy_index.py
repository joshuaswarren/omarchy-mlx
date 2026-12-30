#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Matched ABBA of the production prompt-copy scheduler on synthetic token IDs.

Runs the actual base and checkout versions against identical input streams. This
is host prepare/proposal latency for speculative GPU decode, not GPU timer data
or end-to-end generation throughput. No MLX install or model is needed.
"""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import platform
from random import Random
from statistics import median
import subprocess
from time import perf_counter_ns


ROOT = Path(__file__).resolve().parents[1]
SOURCE = "scripts/omarchy_maya.py"
CASES = (
    (16384, 2, 3, "mixed"),
    (65536, 2, 3, "mixed"),
    (65536, 3, 32, "mixed"),
    (262144, 3, 32, "mixed"),
    (65536, 3, 32, "unique"),
)


def _load(source, label):
    scope = {"__name__": label, "__file__": str(ROOT / SOURCE)}
    exec(compile(source, str(ROOT / SOURCE), "exec"), scope)
    return scope["PromptCopy"]


def _fixture(length, distribution, steps):
    if distribution == "unique":
        return list(range(length)), list(range(length, length + steps))
    rng = Random(6028)
    # Repeated spans with occasional fresh IDs; also contain hot n-grams whose
    # continuation differs after a shared prefix.
    blocks = [[rng.randrange(32_000) for _ in range(48)] for _ in range(80)]
    stream = []
    while len(stream) < length + steps:
        stream.extend(blocks[rng.randrange(len(blocks))])
        stream.append(rng.randrange(32_000))
    return stream[:length], stream[length:length + steps]


def _parity(a, b, prompt, emitted, minimum, maximum):
    old, new = (cls(prompt, minimum, maximum) for cls in (a, b))
    if old.tokens != new.tokens or old.ends != new.ends:
        raise RuntimeError("initial committed index differs")
    for token in emitted:
        for count in (1, 7):  # hit-rate tracking and normal draft reads
            if old.propose(count) != new.propose(count):
                raise RuntimeError("proposal token IDs differ")
        old.append(token)
        new.append(token)
    if old.tokens != new.tokens or old.ends != new.ends:
        raise RuntimeError("updated committed index differs")


def _leg(cls, prompt, emitted, minimum, maximum):
    start = perf_counter_ns()
    session = cls(prompt, minimum, maximum)
    indexed = perf_counter_ns()
    for token in emitted:
        session.propose(7)
        session.append(token)
    done = perf_counter_ns()
    return {"init_ns": indexed - start, "step_ns": (done - indexed) / len(emitted)}


def _bench(a, b, case, cycles, steps):
    length, minimum, maximum, distribution = case
    prompt, emitted = _fixture(length, distribution, steps)
    _parity(a, b, prompt, emitted, minimum, maximum)
    for arm in (a, b, b, a):
        _leg(arm, prompt, emitted, minimum, maximum)
    rounds = [[_leg(arm, prompt, emitted, minimum, maximum) for arm in (a, b, b, a)]
              for _ in range(cycles)]
    summary = {}
    for key in ("init_ns", "step_ns"):
        pairs = [(a1[key] + a2[key]) / (b1[key] + b2[key]) for a1, b1, b2, a2 in rounds]
        summary[key] = {
            "a_median": median((r[0][key] + r[3][key]) / 2 for r in rounds),
            "b_median": median((r[1][key] + r[2][key]) / 2 for r in rounds),
            "paired_median_speedup": median(pairs),
            "pairs_faster": sum(p > 1.0 for p in pairs),
        }
    return {"length": length, "min_ngram": minimum, "max_ngram": maximum,
            "distribution": distribution, "summary": summary, "rounds": rounds}


def _git(*args):
    return subprocess.check_output(["git", "-C", str(ROOT), *args])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", required=True, help="qualified baseline git revision")
    parser.add_argument("--cycles", type=int, default=11)
    parser.add_argument("--steps", type=int, default=2048)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.cycles < 1 or args.steps < 1:
        parser.error("cycles and steps must be positive")
    base = _git("rev-parse", "--verify", f"{args.base}^{{commit}}").decode().strip()
    a_code = _git("show", f"{base}:{SOURCE}")
    b_code = (ROOT / SOURCE).read_bytes()
    a, b = _load(a_code, "before"), _load(b_code, "after")
    rows = [_bench(a, b, case, args.cycles, args.steps) for case in CASES]
    result = {
        "order": "ABBA; same process; warmup excluded",
        "python": platform.python_version(), "platform": platform.platform(),
        "base_commit": base, "checkout_commit": _git("rev-parse", "HEAD").decode().strip(),
        "base_source_sha256": sha256(a_code).hexdigest(),
        "checkout_source_sha256": sha256(b_code).hexdigest(),
        "cycles": args.cycles, "steps_per_leg": args.steps,
        "scope": "host speculative proposal scheduler only",
        "exact_proposal_token_parity": True,
        "cases": rows,
    }
    args.out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    for row in rows:
        print(f"{row['length']:>6} {row['distribution']:>6} "
              f"n={row['min_ngram']}..{row['max_ngram']}: "
              + ", ".join(f"{k} {v['paired_median_speedup']:.3f}x "
                          f"({v['pairs_faster']}/{args.cycles})"
                          for k, v in row["summary"].items()))


if __name__ == "__main__":
    main()
