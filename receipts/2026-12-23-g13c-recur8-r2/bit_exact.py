#!/usr/bin/env python3
"""Three GDN prefill kernels on real models: same output bits, and did each arm run its own kernel?

Correctness only: no speed is measured. Needs a diagnostics wheel, whose profiler names each dispatch.

    bit_exact.py OUT_DIR MODEL...     # one process per arm, then compares; exit 1 on any difference
"""

import json
import os
import subprocess
import sys
from collections import Counter
from pathlib import Path

WANT = {
    "recur8": "GatedDeltaPrefillRecur8BF16",
    "staged": "GatedDeltaPrefillRecur8StagedBF16",
    "two_row": "GatedDeltaPrefillRecur8R2BF16",
}
LENGTHS = (128, 137, 512, 2048)  # 137 is not a multiple of any block size


def run_arm(arm, models):
    import mlx.core as mx
    from mlx_lm import load

    from prefill_abba import leg

    for path in models:
        model, _ = load(path)
        mx.random.seed(0)
        for t in LENGTHS:
            _, sha = leg(model, mx.random.randint(100, 20000, (t + 1,)), arm)
            print(json.dumps({"model": Path(path).name, "T": t, "sha": sha}), flush=True)
        del model
        mx.clear_cache()


def prefill_kernels(profile):
    """GDN prefill dispatches by name. A dispatch stores an index ("e") into the profile's name table ("kn")."""
    names, count = [], Counter()
    for line in profile.read_text().splitlines():
        record = json.loads(line)
        if record["k"] == "kn":
            names = record["names"]
        elif record["k"] == "d":
            count[names[record["e"]]] += 1
    return {n: c for n, c in count.items() if n.startswith("GatedDeltaPrefill")}


def main():
    if sys.argv[1] in WANT:
        return run_arm(sys.argv[1], sys.argv[2:])
    out, models = Path(sys.argv[1]), sys.argv[2:]
    out.mkdir(parents=True, exist_ok=True)
    legs, ok = {}, True
    for arm, want in WANT.items():
        profile = out / f"profile-{arm}.jsonl"
        profile.unlink(missing_ok=True)  # the profiler appends
        done = subprocess.run([sys.executable, __file__, arm, *models], stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                              text=True, check=False, env={**os.environ, "MLX_OMARCHY_GPU_PROFILE": str(profile)})
        if done.returncode:
            print(f"{arm}: exit {done.returncode}\n{done.stdout[-3000:]}", flush=True)
            return 1
        legs[arm] = [json.loads(line) for line in done.stdout.splitlines() if line.startswith("{")]
        ran = prefill_kernels(profile)
        routed = set(ran) == {want}
        ok &= routed and len(legs[arm]) == len(models) * len(LENGTHS)
        print(json.dumps({"arm": arm, "routed": routed, "gdn_prefill_dispatches": ran}), flush=True)
    for row in zip(*legs.values()):
        exact = len({json.dumps(r) for r in row}) == 1
        ok &= exact
        print(json.dumps({"model": row[0]["model"], "T": row[0]["T"], "bit_exact": exact, "sha": [r["sha"] for r in row]}))
    print("end", "PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
