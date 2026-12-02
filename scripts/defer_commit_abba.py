#!/usr/bin/env python3
"""ABBA: deferred commits off vs on at pinned decode length.

Both arms run the same wheel; the arm is MLX_OMARCHY_DEFER_COMMIT=0 vs =1
in the leg's environment, so the wheel-stamp assertion and the A/B rule
are satisfied by one build. Legs alternate off, on, on, off per cycle so
machine drift lands on both arms symmetrically; --cycles N runs 4N legs.

Done rules (same shape as inkling2_mtp_abba.py):
  - identical ids_sha256_16 across ALL legs. Deferral changes submission
    timing, never arithmetic, so any divergence is a defect.
  - decode tok/s reported as per-arm medians; the ratio is the speedup.

Usage on M5 (G17C) or M6 (G18G):
    python3 scripts/defer_commit_abba.py \
        --model /path/to/Qwen3.8-2B-mlx-4Bit \
        --prompt "..." --tokens 64 --cycles 5

Self-test (no GPU, no mlx): python3 defer_commit_abba.py --self-test

Exit codes: 0 measured and identical; 1 ID divergence or leg failure;
2 bad invocation.
"""

import argparse
import json
import os
import statistics
import subprocess
import sys
from pathlib import Path

BENCH = Path(__file__).with_name("bench_decode.py")
RESULT_PREFIX = '{"engine": "bench_decode"'
ENV_NAME = "MLX_OMARCHY_DEFER_COMMIT"
ARMS = {"off": "0", "on": "1"}


def leg_plan(cycles):
    """ABBA order: one cycle is off, on, on, off."""
    out = []
    for _ in range(cycles):
        out += ["off", "on", "on", "off"]
    return out


def parse_leg(stdout):
    """Pull the bench_decode result line."""
    row = None
    for line in stdout.splitlines():
        if line.startswith(RESULT_PREFIX):
            row = json.loads(line)
    if row is None:
        raise ValueError("no bench_decode result line in leg output")
    return row


def run_leg(arm, model, prompt, tokens, wheel, extra):
    cmd = [sys.executable, str(BENCH), "--model", str(model),
           "--prompt", prompt, "--tokens", str(tokens)]
    if wheel:
        cmd += ["--wheel", str(wheel)]
    cmd += list(extra)
    env = dict(os.environ)
    env[ENV_NAME] = ARMS[arm]
    proc = subprocess.run(cmd, capture_output=True, text=True, env=env)
    if proc.returncode != 0:
        tail = "\n".join((proc.stderr or proc.stdout).splitlines()[-10:])
        raise RuntimeError(f"{arm} leg exited {proc.returncode}:\n{tail}")
    row = parse_leg(proc.stdout)
    row["env_value"] = ARMS[arm]
    return row


def summarize(legs):
    """Per-arm median decode tok/s + the digest set; legs are parse rows."""
    by_arm = {}
    for arm, row in legs:
        by_arm.setdefault(arm, []).append(row)
    digests = {row["ids_sha256_16"] for _, row in legs}
    wheels = {row.get("wheel_stamp") for _, row in legs
              if row.get("wheel_stamp")}
    summary = {"digests": sorted(digests), "identical": len(digests) == 1,
               "wheel_stamps": sorted(wheels), "arms": {}}
    for arm, rows in by_arm.items():
        rates = [r["decode_tps"] for r in rows]
        summary["arms"][arm] = {
            "legs": len(rows),
            "median_decode_tps": round(statistics.median(rates), 4),
            "rates": rates,
        }
    off = summary["arms"].get("off", {}).get("median_decode_tps")
    on = summary["arms"].get("on", {}).get("median_decode_tps")
    summary["speedup"] = round(on / off, 4) if off and on else None
    return summary


def print_table(legs, summary):
    for i, (arm, row) in enumerate(legs):
        print(f"leg {i}: {arm:3s} ({ENV_NAME}={row['env_value']}) "
              f"decode {row['decode_tps']:.2f} tok/s "
              f"ids={row['ids_sha256_16']}")
    for arm in ("off", "on"):
        arm_s = summary["arms"].get(arm)
        if arm_s:
            print(f"{arm:3s} median {arm_s['median_decode_tps']:.2f} tok/s "
                  f"over {arm_s['legs']} legs")
    if summary["speedup"]:
        print(f"speedup {summary['speedup']:.3f}x (on/off)")
    print(f"ids identical: {summary['identical']} "
          f"digests={summary['digests']}")


def self_test():
    legs = [(a, {"decode_tps": t, "ids_sha256_16": "abc",
                 "env_value": ARMS[a]})
            for a, t in zip(leg_plan(2),
                            [38.0, 40.1, 39.9, 38.2, 38.1, 40.0, 40.2, 38.0])]
    s = summarize(legs)
    assert s["identical"]
    assert s["arms"]["off"]["median_decode_tps"] == statistics.median(
        [38.0, 38.2, 38.1, 38.0])
    assert s["speedup"] == round(
        statistics.median([40.1, 39.9, 40.0, 40.2]) /
        s["arms"]["off"]["median_decode_tps"], 4)
    div = legs[:1] + [("on", {"decode_tps": 40.0, "ids_sha256_16": "xyz",
                              "env_value": "1"})] + legs[2:]
    assert not summarize(div)["identical"]
    parsed = parse_leg('noise\n{"engine": "bench_decode", "decode_tps": 1.0}\n')
    assert parsed["decode_tps"] == 1.0
    print("self-test OK")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", help="model dir (passed to bench_decode)")
    ap.add_argument("--prompt", default="What is the capital of France?")
    ap.add_argument("--tokens", type=int, default=64)
    ap.add_argument("--cycles", type=int, default=5)
    ap.add_argument("--wheel", help="wheel file for provenance assertion")
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("extra", nargs="*", help="extra bench_decode.py args")
    args = ap.parse_args()
    if args.self_test:
        self_test()
        return 0
    if not args.model:
        print("--model is required", file=sys.stderr)
        return 2
    legs = []
    for i, arm in enumerate(leg_plan(args.cycles)):
        row = run_leg(arm, args.model, args.prompt, args.tokens,
                      args.wheel, args.extra)
        legs.append((arm, row))
        print(f"leg {i}: {arm} -> {row['decode_tps']:.2f} tok/s",
              flush=True)
    summary = summarize(legs)
    print()
    print_table(legs, summary)
    print("result: " + json.dumps(summary, sort_keys=True))
    return 0 if summary["identical"] else 1


if __name__ == "__main__":
    sys.exit(main())
