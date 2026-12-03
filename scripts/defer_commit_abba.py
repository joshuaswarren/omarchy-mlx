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

Other env levers use the same harness via --arm-env/--a/--b, e.g. a
batch-work sweep on an uncalibrated board:
    python3 scripts/defer_commit_abba.py \
        --arm-env MLX_OMARCHY_BATCH_WORK --a 100000 --b 400000 \
        --model ... --tokens 64 --cycles 5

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
PROVENANCE_PREFIX = "provenance: "


def leg_plan(cycles):
    """ABBA order: one cycle is A, B, B, A."""
    out = []
    for _ in range(cycles):
        out += ["A", "B", "B", "A"]
    return out


def parse_leg(stdout):
    """Pull the bench_decode result line and the provenance line.

    The result serializes sort_keys=True so no fixed key is first;
    identify the row by its "engine" field after parsing.
    """
    row = None
    provenance = None
    for line in stdout.splitlines():
        if line.startswith(PROVENANCE_PREFIX):
            provenance = line[len(PROVENANCE_PREFIX):]
            continue
        try:
            parsed = json.loads(line)
        except ValueError:
            continue
        if parsed.get("engine") == "bench_decode":
            row = parsed
    if row is None:
        raise ValueError("no bench_decode result line in leg output")
    row["provenance"] = provenance
    return row


def run_leg(arm, env_name, arms, model, prompt, tokens, wheel, extra):
    cmd = [sys.executable, str(BENCH), "--model", str(model),
           "--prompt", prompt, "--tokens", str(tokens)]
    if wheel:
        cmd += ["--wheel", str(wheel)]
    cmd += list(extra)
    env = dict(os.environ)
    if arms[arm] == "unset":
        env.pop(env_name, None)
    else:
        env[env_name] = arms[arm]
    proc = subprocess.run(cmd, capture_output=True, text=True, env=env)
    if proc.returncode != 0:
        tail = "\n".join((proc.stderr or proc.stdout).splitlines()[-10:])
        raise RuntimeError(f"{arm} leg exited {proc.returncode}:\n{tail}")
    row = parse_leg(proc.stdout)
    row["env_value"] = arms[arm]
    return row


def summarize(legs):
    """Per-arm median decode tok/s + the digest set; legs are parse rows."""
    by_arm = {}
    for arm, row in legs:
        by_arm.setdefault(arm, []).append(row)
    digests = {row["ids_sha256_16"] for _, row in legs}
    provenances = {row.get("provenance") for _, row in legs}
    summary = {"digests": sorted(digests), "identical": len(digests) == 1,
               "provenance": (next(iter(provenances))
                              if len(provenances) == 1 else None),
               "provenance_mixed": len(provenances) != 1,
               "arms": {}}
    for arm, rows in by_arm.items():
        rates = [r["decode_tps"] for r in rows]
        summary["arms"][arm] = {
            "legs": len(rows),
            "median_decode_tps": round(statistics.median(rates), 4),
            "rates": rates,
        }
    a = summary["arms"].get("A", {}).get("median_decode_tps")
    b = summary["arms"].get("B", {}).get("median_decode_tps")
    summary["speedup"] = round(b / a, 4) if a and b else None
    return summary


def print_table(legs, summary, env_name):
    for i, (arm, row) in enumerate(legs):
        print(f"leg {i}: {arm} ({env_name}={row['env_value']}) "
              f"decode {row['decode_tps']:.2f} tok/s "
              f"ids={row['ids_sha256_16']}")
    for arm in ("A", "B"):
        arm_s = summary["arms"].get(arm)
        if arm_s:
            print(f"{arm} median {arm_s['median_decode_tps']:.2f} tok/s "
                  f"over {arm_s['legs']} legs")
    if summary["speedup"]:
        print(f"speedup {summary['speedup']:.3f}x (B/A)")
    print(f"ids identical: {summary['identical']} "
          f"digests={summary['digests']}")
    if summary.get("provenance"):
        print(f"provenance: {summary['provenance']}")
    if summary.get("provenance_mixed"):
        print("WARNING: provenance differed across legs — legs did not run "
              "the same loaded binary")


def self_test():
    arms = {"A": "0", "B": "1"}
    prov = "mlx-omarchy 0.32.2.dev0+abc1234 mx=0.3.2 verified=True h=x f=sha"
    legs = [(a, {"decode_tps": t, "ids_sha256_16": "abc",
                 "env_value": arms[a], "provenance": prov})
            for a, t in zip(leg_plan(2),
                            [38.0, 40.1, 39.9, 38.2, 38.1, 40.0, 40.2, 38.0])]
    s = summarize(legs)
    assert s["identical"]
    assert s["provenance"] == prov and not s["provenance_mixed"]
    assert s["arms"]["A"]["median_decode_tps"] == statistics.median(
        [38.0, 38.2, 38.1, 38.0])
    assert s["speedup"] == round(
        statistics.median([40.1, 39.9, 40.0, 40.2]) /
        s["arms"]["A"]["median_decode_tps"], 4)
    div = legs[:1] + [("B", {"decode_tps": 40.0, "ids_sha256_16": "xyz",
                            "env_value": "1", "provenance": prov})] + legs[2:]
    assert not summarize(div)["identical"]
    mixed = legs[:1] + [("B", {**legs[1][1], "provenance": "other"})] + legs[2:]
    assert summarize(mixed)["provenance_mixed"]
    # Real legs serialize sort_keys=True: decode_tps sorts before engine,
    # so the row is identified by its "engine" field, not a key prefix.
    parsed = parse_leg('noise\nprovenance: p1 lib=sha256:00\n'
                       '{"decode_tps": 1.0, "engine": "bench_decode"}\n')
    assert parsed["decode_tps"] == 1.0 and parsed["provenance"].startswith("p1")
    print("self-test OK")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", help="model dir (passed to bench_decode)")
    ap.add_argument("--prompt", default="What is the capital of France?")
    ap.add_argument("--tokens", type=int, default=64)
    ap.add_argument("--cycles", type=int, default=5)
    ap.add_argument("--wheel", help="wheel file for provenance assertion")
    ap.add_argument("--arm-env", default="MLX_OMARCHY_DEFER_COMMIT",
                    help="env var the A/B arms set (default: defer commit)")
    ap.add_argument("--a", default="0",
                    help="value for arm A; 'unset' pops the variable so "
                    "the leg runs the shipped default")
    ap.add_argument("--b", default="1",
                    help="value for arm B; 'unset' pops the variable")
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("extra", nargs="*", help="extra bench_decode.py args")
    args = ap.parse_args()
    if args.self_test:
        self_test()
        return 0
    if not args.model:
        print("--model is required", file=sys.stderr)
        return 2
    arms = {"A": args.a, "B": args.b}
    legs = []
    for i, arm in enumerate(leg_plan(args.cycles)):
        row = run_leg(arm, args.arm_env, arms, args.model, args.prompt,
                      args.tokens, args.wheel, args.extra)
        legs.append((arm, row))
        print(f"leg {i}: {arm} -> {row['decode_tps']:.2f} tok/s",
              flush=True)
    summary = summarize(legs)
    print()
    print_table(legs, summary, args.arm_env)
    print("result: " + json.dumps(summary, sort_keys=True))
    return 0 if summary["identical"] else 1


if __name__ == "__main__":
    sys.exit(main())
