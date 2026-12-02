#!/usr/bin/env python3
"""ABBA: plain greedy vs Inkling2 MTP draft+verify at pinned decode length.

Every leg is a bench_decode.py subprocess; --mtp toggles the arm. Legs
alternate A (greedy) / B (mtp) / B / A per cycle so machine drift lands
on both arms symmetrically; --cycles N runs 4N legs (2N per arm). Both
arms run the same wheel and the same model dir - the mtp arm attaches
mtp.safetensors beside the target weights, nothing else differs.

Done rules:
  - identical ids_sha256_16 across ALL legs. Draft+verify is greedy-exact
    by construction, so any divergence is a defect, not a slower kernel.
  - decode tok/s reported as per-arm medians over the pinned-length legs;
    the ratio is the speedup.

Self-test (no GPU, no mlx): python3 inkling2_mtp_abba.py --self-test
exercises the leg plan, the result-line parser, the divergence check,
and the summary on synthetic records.

Exit codes: 0 measured and identical; 1 ID divergence or leg failure;
2 bad invocation.
"""

import argparse
import json
import statistics
import subprocess
import sys
import time
from pathlib import Path

BENCH = Path(__file__).with_name("bench_decode.py")


def leg_plan(cycles):
    """ABBA order: one cycle is greedy, mtp, mtp, greedy."""
    out = []
    for _ in range(cycles):
        out += ["greedy", "mtp", "mtp", "greedy"]
    return out


def parse_leg(stdout):
    """Pull the bench_decode result line and the draft-accept count."""
    row = None
    for line in stdout.splitlines():
        if not line.startswith("{"):
            continue
        try:
            cand = json.loads(line)
        except ValueError:
            continue
        if isinstance(cand, dict) and cand.get("engine") == "bench_decode":
            row = cand
    if row is None:
        raise ValueError("no bench_decode result line in leg output")
    return row


def run_leg(arm, model, prompt, tokens, extra):
    cmd = [sys.executable, str(BENCH), "--model", str(model),
           "--prompt", prompt, "--tokens", str(tokens)]
    if arm == "mtp":
        cmd.append("--mtp")
    cmd += list(extra)
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        tail = "\n".join((proc.stderr or proc.stdout).splitlines()[-10:])
        raise RuntimeError(f"{arm} leg exited {proc.returncode}:\n{tail}")
    return parse_leg(proc.stdout)


def summarize(legs):
    """Per-arm median decode tok/s + the digest set; legs are parse rows."""
    by_arm = {}
    for arm, row in legs:
        by_arm.setdefault(arm, []).append(row)
    digests = {row["ids_sha256_16"] for _, row in legs}
    summary = {"digests": sorted(digests), "identical": len(digests) == 1,
               "arms": {}}
    for arm, rows in by_arm.items():
        rates = [r["decode_tps"] for r in rows]
        drafts = [r["mtp_from_draft"] for r in rows
                  if r.get("mtp_from_draft") is not None]
        summary["arms"][arm] = {
            "legs": len(rows),
            "median_decode_tps": round(statistics.median(rates), 4),
            "rates": rates,
            "median_from_draft": (statistics.median(drafts)
                                  if drafts else None),
        }
    a = summary["arms"].get("greedy", {}).get("median_decode_tps")
    b = summary["arms"].get("mtp", {}).get("median_decode_tps")
    summary["speedup"] = round(b / a, 4) if a and b else None
    return summary


def print_table(legs, summary):
    for i, (arm, row) in enumerate(legs):
        print(f"leg {i}: {arm:6s} decode {row['decode_tps']:.2f} tok/s "
              f"over {row['generated']} tokens "
              f"ids_sha256_16={row['ids_sha256_16']} "
              f"from_draft={row.get('mtp_from_draft')}")
    for arm in ("greedy", "mtp"):
        s = summary["arms"].get(arm)
        if s:
            print(f"{arm:6s} median {s['median_decode_tps']:.2f} tok/s "
                  f"({s['legs']} legs)")
    if summary["speedup"]:
        print(f"mtp speedup {summary['speedup']:.3f}x")
    if not summary["identical"]:
        print("FAILED: generated IDs diverged between arms - "
              "draft+verify is not greedy-exact", file=sys.stderr)


def _fake_row(tps, digest="d1", drafts=None, n=64):
    return {"engine": "bench_decode", "decode_tps": tps,
            "generated": n, "ids_sha256_16": digest,
            "mtp_from_draft": drafts, "prefill_s": 1.0}


def self_test():
    # ABBA order, drift-symmetric
    assert leg_plan(1) == ["greedy", "mtp", "mtp", "greedy"]
    assert leg_plan(2)[:4] == leg_plan(2)[4:] == leg_plan(1)
    # Parser picks the JSON line out of full bench output; the fixture is the
    # real bench_decode.result_line (sort_keys output, engine not first)
    import importlib.util
    _bspec = importlib.util.spec_from_file_location("bench_decode", BENCH)
    _bench = importlib.util.module_from_spec(_bspec)
    _bspec.loader.exec_module(_bench)
    out = ("provenance wheel 0.32.2.dev0+abcdefg\n"
           "decode 5.22 tok/s over 63 tokens (64 requested, EOS suppressed)\n"
           "mtp from_draft 31\n"
           + _bench.result_line(5.22, list(range(64)), 1_000_000_000,
                                mtp_from_draft=31) + "\n")
    row = parse_leg(out)
    assert row["decode_tps"] == 5.22 and row["mtp_from_draft"] == 31
    try:
        parse_leg("no result here\n")
    except ValueError:
        pass
    else:
        raise AssertionError("parser accepted output with no result line")
    # Identical-digest summary + speedup
    legs = [("greedy", _fake_row(3.30)), ("mtp", _fake_row(5.20, drafts=31)),
            ("mtp", _fake_row(5.24, drafts=30)),
            ("greedy", _fake_row(3.34))]
    s = summarize(legs)
    assert s["identical"] and s["arms"]["mtp"]["median_from_draft"] == 30.5
    assert abs(s["speedup"] - 5.22 / 3.32) < 0.01, s
    # Divergence is detected, never hidden
    legs_bad = legs + [("mtp", _fake_row(5.0, digest="d2", drafts=20))]
    s_bad = summarize(legs_bad)
    assert not s_bad["identical"] and s_bad["digests"] == ["d1", "d2"]
    print("self-test: OK")


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--model", required=False,
                    help="model dir carrying mtp.safetensors + mtp_config")
    ap.add_argument("--prompt", default=None)
    ap.add_argument("--tokens", type=int, default=64,
                    help="pinned decode length per leg (not a cap)")
    ap.add_argument("--cycles", type=int, default=2,
                    help="ABBA cycles; 4 legs each, 2 per arm (default 2)")
    ap.add_argument("--extra", nargs="*", default=[],
                    help="extra args forwarded to every bench_decode leg "
                         "(e.g. --wheel PATH --raw-prompt)")
    ap.add_argument("--out", default=None,
                    help="append the summary JSON to this file")
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args()

    if args.self_test:
        self_test()
        return
    if not args.model or not args.prompt:
        ap.error("--model and --prompt are required")
    if args.cycles < 1:
        ap.error("--cycles must be >= 1")

    legs = []
    for i, arm in enumerate(leg_plan(args.cycles)):
        t0 = time.monotonic()
        row = run_leg(arm, args.model, args.prompt, args.tokens, args.extra)
        print(f"leg {i} {arm} done in {time.monotonic() - t0:.0f}s",
              file=sys.stderr)
        legs.append((arm, row))
    summary = summarize(legs)
    print_table(legs, summary)
    line = json.dumps({"engine": "inkling2_mtp_abba", "model":
                       str(args.model), "tokens": args.tokens,
                       "legs": [[a, r] for a, r in legs],
                       "summary": summary}, sort_keys=True)
    print(line)
    if args.out:
        with open(args.out, "a") as f:
            f.write(line + "\n")
    sys.exit(0 if summary["identical"] else 1)


if __name__ == "__main__":
    main()
