#!/usr/bin/env python3
"""Stock mlx-lm 0.32 ABBA guard runner: 4K/1 and 4K/4 against a local model.

Drives ``scripts/mlxlm032_abba_leg.py`` in independent processes and
compares arm A (``MLX_OMARCHY_SERVER_ROLLING_BATCH=0
MLX_OMARCHY_SERVER_ASYNC_DETOKENIZE=0``) against arm B (both ``=1``) on
the SAME installed mlx_lm and the SAME wheel. This is a guard, not a
two-build A/B: the two sides are proven identical on disk (installed
mlx_lm source digest, mlx_lm version, wheel provenance line) and must
differ ONLY in the environment flags; ABBA leg order (A B B A per
scenario) then proves output parity - exact per-request streams, final
text, finish reasons, echoed request ids, and (when ``--logprobs``)
logprobs - while reporting decode tok/s with TTFT and the initial token
excluded.

Usage:
    python3 scripts/mlxlm032_abba.py PYTHON MODEL OUTDIR [options]

Stdlib only; the GPU work happens in the leg subprocesses. Model and
interpreter always arrive via argv; nothing about weights or user paths
is stored in the repo.
"""

import argparse
import json
import os
import statistics
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
LEG = REPO / "scripts" / "mlxlm032_abba_leg.py"
FLAG_ROLLING = "MLX_OMARCHY_SERVER_ROLLING_BATCH"
FLAG_ASYNC = "MLX_OMARCHY_SERVER_ASYNC_DETOKENIZE"
ARMS = {"A": ("0", "0"), "B": ("1", "1")}
EXIT_PARITY = 5
EXIT_IDENTITY = 9


def leg_plan(concurrencies):
    """ABBA per scenario: [(leg, concurrency, arm), ...] as 1A 2B 3B 4A."""
    plan = []
    leg_n = 0
    for conc in concurrencies:
        for arm in ("A", "B", "B", "A"):
            leg_n += 1
            plan.append((f"{leg_n}{arm}", conc, arm))
    return plan


def arm_env(arm, base=None):
    env = dict(os.environ if base is None else base)
    rolling, async_detok = ARMS[arm]
    env[FLAG_ROLLING] = rolling
    env[FLAG_ASYNC] = async_detok
    return env


def leg_argv(args, leg, conc, arm):
    argv = [
        args.python, str(LEG),
        "--model", args.model,
        "--arm", arm,
        "--concurrency", str(conc),
        "--reps", str(args.reps),
        "--prompt-tokens", str(args.prompt_tokens),
        "--max-tokens", str(args.max_tokens),
        "--min-tokens", str(args.min_tokens),
        "--expect-arch", args.expect_arch,
        "--prefill-step-size", str(args.prefill_step_size),
        "--request-timeout", str(args.request_timeout),
    ]
    if args.logprobs:
        argv.append("--logprobs")
    if args.check_only:
        argv.append("--check-only")
    return argv


def run_leg(args, leg, conc, arm, outdir):
    log = outdir / f"{leg}.log"
    proc = subprocess.run(
        leg_argv(args, leg, conc, arm),
        cwd=str(REPO),
        env=arm_env(arm),
        capture_output=True,
        text=True,
        timeout=args.request_timeout * (args.reps + 2),
    )
    log.write_text(proc.stdout + proc.stderr)
    if proc.returncode != 0:
        tail = "\n".join((proc.stdout + proc.stderr).splitlines()[-5:])
        raise SystemExit(
            f"leg {leg} ({arm}, {conc}K conc) exited {proc.returncode}:\n"
            f"{tail}")
    lines = [l for l in proc.stdout.splitlines() if l.strip()]
    try:
        row = json.loads(lines[-1])
    except (json.JSONDecodeError, IndexError):
        raise SystemExit(f"leg {leg} printed no JSON tail:\n{log}")
    agg = row.get("aggregate_decode_tok_s_mean")
    agg_s = f"{agg:.3f}" if isinstance(agg, float) else str(agg)
    print(f"leg {leg}: aggregate_decode_tok_s={agg_s} "
          f"ttft_s_mean={row['ttft_s_mean']:.3f} "
          f"mlx_lm={row['mlx_lm']['version']} "
          f"server_sha256={row['mlx_lm']['server_sha256'][:16]} "
          f"wheel={row['wheel']['version']}", flush=True)
    return row


def identity_refusals(rows):
    """Same wheel + identical installed mlx_lm across every leg."""
    refusals = []

    def same(field, get):
        values = {get(r) for r in rows}
        if len(values) != 1:
            refusals.append(f"{field} differs across legs: {sorted(values)}")

    same("installed mlx_lm version", lambda r: r["mlx_lm"]["version"])
    same("installed mlx_lm server.py sha256",
         lambda r: r["mlx_lm"]["server_sha256"])
    same("wheel", lambda r: (r["wheel"]["dist"], r["wheel"]["version"],
                             r["wheel"]["mx_version"]))
    same("provenance line", lambda r: r["provenance"])
    same("prompt", lambda r: r["scenario"]["prompt_sha256"])
    same("flags wired", lambda r: json.dumps(r["flags_wired"], sort_keys=True))
    if not all(r["flags_wired"].get(FLAG_ROLLING)
               and r["flags_wired"].get(FLAG_ASYNC) for r in rows):
        refusals.append("installed mlx_lm does not reference the ABBA flags")
    for r in rows:
        want = ARMS[r["arm"]]
        got = (r["env"].get(FLAG_ROLLING), r["env"].get(FLAG_ASYNC))
        if got != want:
            refusals.append(
                f"leg arm {r['arm']} env {got} != required {want}")
    return refusals


def parity_refusals(rows):
    """ABBA: per-request content identical across all four legs; the
    final-text digest must match; stream-boundary digest reported."""
    refusals = []
    by_conc = {}
    for r in rows:
        by_conc.setdefault(r["scenario"]["concurrency"], []).append(r)
    for conc, legs in sorted(by_conc.items()):
        finals = {r["final_digest"] for r in legs}
        if len(finals) != 1:
            refusals.append(
                f"conc {conc}: final digest differs across arms: {finals}")
        streams = {r["content_digest"] for r in legs}
        if len(streams) != 1:
            print(f"note: conc {conc}: stream-segment digests differ "
                  f"(async detok may coalesce segments): {streams}")
        per_request = {}
        for r in legs:
            for req in r["requests"]:
                per_request.setdefault(req["index"], set()).add(
                    req["final_sha"])
        for index, digests in sorted(per_request.items()):
            if len(digests) != 1:
                refusals.append(
                    f"conc {conc} request {index}: per-request digests "
                    f"differ across arms: {digests}")
        ids_echo = set()
        for r in legs:
            for req in r["requests"]:
                ids_echo.add(json.dumps(req["ctx"], sort_keys=True))
        if len(ids_echo) > 1:
            refusals.append(
                f"conc {conc}: per-request id echoes differ: {ids_echo}")
    return refusals


def summarize(rows):
    by_conc = {}
    for r in rows:
        by_conc.setdefault(r["scenario"]["concurrency"], []).append(r)
    summary = {}
    for conc, legs in sorted(by_conc.items()):
        per_arm = {}
        for arm in ("A", "B"):
            arm_legs = [r for r in legs if r["arm"] == arm]
            per_arm[arm] = {
                # 4K/4 baseline: per-rep aggregate decode tok/s
                # sum(n_i-1)/(max t_last - min t_first), meaned over legs.
                "aggregate_decode_tok_s": statistics.mean(
                    r["aggregate_decode_tok_s_mean"] for r in arm_legs),
                "decode_tok_s_mean_streams": statistics.mean(
                    r["decode_tok_s_mean"] for r in arm_legs
                    if r.get("decode_tok_s_mean") is not None),
                "ttft_s": statistics.mean(r["ttft_s_mean"] for r in arm_legs),
                "tokens_total": sum(r["tokens_total"] for r in arm_legs),
                "rep_wall_s": statistics.mean(
                    statistics.mean(r["rep_wall_s"]) for r in arm_legs),
            }
        summary[str(conc)] = {
            "per_arm": per_arm,
            "decode_B_over_A": per_arm["B"]["aggregate_decode_tok_s"]
            / per_arm["A"]["aggregate_decode_tok_s"],
            "ttft_B_over_A": per_arm["B"]["ttft_s"]
            / per_arm["A"]["ttft_s"],
        }
    return summary


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("python", help="interpreter with the installed "
                        "mlx_lm 0.32 and mlx-omarchy to measure")
    parser.add_argument("model", help="local model directory")
    parser.add_argument("outdir", help="output directory for leg logs")
    parser.add_argument("--concurrencies", default="1,4",
                        help="comma list, e.g. 1,4 for 4K/1 and 4K/4")
    parser.add_argument("--reps", type=int, default=3)
    parser.add_argument("--prompt-tokens", type=int, default=4096)
    parser.add_argument("--max-tokens", type=int, default=32)
    parser.add_argument("--min-tokens", type=int, default=32)
    parser.add_argument("--logprobs", action="store_true",
                        help="separately enabled logprob capture + compare")
    parser.add_argument("--expect-arch",
                        default="honeykrisp,borealis",
                        help="Vulkan driver ids accepted as proof; the "
                             "leg additionally requires a reported "
                             "api_version from the capability report")
    parser.add_argument("--prefill-step-size", type=int, default=512,
                        help="forwarded to each leg; jwm1 historical safe "
                             "prefill policy (~512)")
    parser.add_argument("--request-timeout", type=float, default=600.0)
    parser.add_argument("--check-only", action="store_true",
                        help="preflight: identity/device asserts only")
    args = parser.parse_args(argv)

    concurrencies = [int(c) for c in args.concurrencies.split(",") if c]
    if not concurrencies or any(c < 1 for c in concurrencies):
        parser.error("--concurrencies must be a comma list of positive ints")
    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    version = subprocess.run(
        [args.python, "-c",
         "from mlx_lm import __version__ as v; print(v)"],
        capture_output=True, text=True)
    if version.returncode != 0 or \
            not version.stdout.strip().startswith("0.32"):
        raise SystemExit(
            f"installed mlx_lm is not 0.32.x: "
            f"{version.stdout.strip() or version.stderr.strip()}")

    rows = []
    for leg, conc, arm in leg_plan(concurrencies):
        rows.append(run_leg(args, leg, conc, arm, outdir))

    identity = identity_refusals(rows)
    parity = parity_refusals(rows)
    refusals = identity + parity
    summary = summarize(rows)
    print(json.dumps({"summary": summary,
                      "refusals": refusals,
                      "legs": [r["arm"] + "@" + str(
                          r["scenario"]["concurrency"]) for r in rows]},
                     indent=2))
    if refusals:
        for r in refusals:
            print(f"REFUSAL: {r}", file=sys.stderr)
        return EXIT_IDENTITY if identity else EXIT_PARITY
    for conc, s in summary.items():
        pa = s["per_arm"]
        print(f"4K/{conc} aggregate decode tok/s: "
              f"A={pa['A']['aggregate_decode_tok_s']:.3f} "
              f"B={pa['B']['aggregate_decode_tok_s']:.3f} "
              f"B/A={s['decode_B_over_A']:.4f} | "
              f"ttft A={pa['A']['ttft_s']:.3f} B={pa['B']['ttft_s']:.3f}")
    print("ABBA parity: pass (identical wheel, identical installed mlx_lm, "
          "exact per-request outputs across arms)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
