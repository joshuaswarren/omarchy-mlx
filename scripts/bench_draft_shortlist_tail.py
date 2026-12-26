#!/usr/bin/env python3
"""ABBA: DraftShortlist tail ring vs legacy concat record+logits rounds.

The draft-only vocab shortlist (Workbook #187) appends newly emitted ids to
a session tail every decode round. The legacy path concatenates gathered
rows onto each bank buffer (a full reallocating copy per tensor per call);
the ring path scatters into capacity reserved at first fill, and reset()
becomes a count move with no buffer slicing.

Both arms run in this process over the same head: each leg builds a fresh
DraftShortlist (base gather untimed), then times R rounds of
``record(fresh_ids) + logits(x) + mx.eval`` - the per-round work the decode
loop pays. Legs alternate ring / concat / concat / ring per cycle so drift
lands symmetrically; ``--cycles N`` runs 4N legs.

Done rules:
  - ``_col_ids`` and the last-round logits are bit-identical across arms on
    every paired leg. The ring only changes how rows land in the buffer, so
    any divergence is a defect, not a slower kernel.
  - median us/round reported per arm; the ratio is the speedup.

Self-test (no GPU, no mlx): ``--self-test`` exercises the leg plan, the
parity check, and the summary on synthetic records.
"""

import argparse
import json
import os
import statistics
import subprocess
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "serve"))
sys.path.insert(0, str(REPO / "scripts"))

ENV_BASE = {
    "MLX_OMARCHY_DRAFT_SHORTLIST": "1",
    "MLX_OMARCHY_DRAFT_LEAD_ROWS": "4096",
    "MLX_OMARCHY_DRAFT_SPECIAL_ROWS": "256",
}


def leg_plan(cycles):
    """ABBA order: one cycle is ring, concat, concat, ring."""
    out = []
    for _ in range(cycles):
        out += ["ring", "concat", "concat", "ring"]
    return out


def check_parity(ring_leg, concat_leg):
    """Paired legs must agree on column ids and final logits, bit-exact."""
    ok = (
        ring_leg["col_ids"] == concat_leg["col_ids"]
        and ring_leg["logits_equal_self_check"]
        and concat_leg["logits_equal_self_check"]
    )
    return ok


def summarize(legs):
    """Per-arm median us/round; parity flag across every ring/concat pair."""
    by_arm = {"ring": [], "concat": []}
    for arm, row in legs:
        by_arm[arm].extend(row["round_us"])
    arms = {}
    for arm, vals in by_arm.items():
        arms[arm] = {
            "median_us_per_round": statistics.median(vals) if vals else None,
            "rounds": len(vals),
        }
    med_r = arms["ring"]["median_us_per_round"]
    med_c = arms["concat"]["median_us_per_round"]
    ratio = (med_c / med_r) if med_r and med_c else None
    return {"arms": arms, "speedup": ratio}


def run_leg(arm, mx, head, x, cand_ids, rounds, per, tail_max):
    """One leg: fresh shortlist, R timed record+logits rounds."""
    from mlx_omarchy_ergo.draft_shortlist import DraftShortlist

    env = dict(ENV_BASE)
    env["MLX_OMARCHY_DRAFT_TAIL_MAX"] = str(tail_max)
    env["MLX_OMARCHY_DRAFT_TAIL_RING"] = "1" if arm == "ring" else "0"
    saved = {k: os.environ.get(k) for k in env}
    os.environ.update(env)
    try:
        sl = DraftShortlist(head)
    finally:
        for k, v in saved.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
    if not sl.enabled:
        raise RuntimeError("shortlist disabled; check vocab/lead/special sizes")

    round_us = []
    k = 0
    for _ in range(rounds):
        ids = cand_ids[k : k + per]
        k += per
        t0 = time.perf_counter()
        sl.record(ids)
        out = sl.logits(x)
        mx.eval(out)
        round_us.append((time.perf_counter() - t0) * 1e6)
    # Parity material: column ids plus a self-check against the full head.
    full = head(x)
    sub = sl.logits(x)
    ids_arr = mx.array(sl._col_ids, dtype=mx.int32)
    oracle = mx.take(full, ids_arr, axis=-1)
    eq = sub.dtype == oracle.dtype and bool(mx.array_equal(sub.view(mx.uint8), oracle.view(mx.uint8)))
    return {
        "col_ids": list(sl._col_ids),
        "logits_equal_self_check": eq,
        "round_us": round_us,
    }


def self_test():
    plan = leg_plan(2)
    assert len(plan) == 8
    assert plan[:4] == ["ring", "concat", "concat", "ring"]
    legs = []
    for i, arm in enumerate(plan):
        base = 100.0 if arm == "ring" else 400.0
        legs.append(
            (arm, {"col_ids": [1, 2, 3], "logits_equal_self_check": True,
                   "round_us": [base + i, base]})
        )
    # Pairwise parity: every ring leg matches every concat leg.
    rings = [r for a, r in legs if a == "ring"]
    cats = [r for a, r in legs if a == "concat"]
    assert all(check_parity(r, c) for r in rings for c in cats)
    assert not check_parity(rings[0], {**cats[0], "logits_equal_self_check": False})
    assert not check_parity({**rings[0], "logits_equal_self_check": False}, cats[0])
    s = summarize(legs)
    assert s["speedup"] > 1.0
    print(json.dumps({"self_test": "ok", "summary": s}))
    return 0


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--vocab", type=int, default=32768)
    ap.add_argument("--hidden", type=int, default=1024)
    ap.add_argument("--tail", type=int, default=512)
    ap.add_argument("--rounds", type=int, default=200)
    ap.add_argument("--ids-per-round", type=int, default=2)
    ap.add_argument("--cycles", type=int, default=3)
    ap.add_argument("--quant", action="store_true", help="QuantizedLinear head")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args()

    if args.self_test:
        return self_test()

    import mlx.core as mx
    import mlx.nn as nn
    from mlx_provenance import installed_provenance

    if args.rounds * args.ids_per_round > args.tail:
        ap.error("rounds * ids-per-round must not exceed --tail (cap fills)")
    need = args.rounds * args.ids_per_round
    base_rows = int(ENV_BASE["MLX_OMARCHY_DRAFT_LEAD_ROWS"]) + int(
        ENV_BASE["MLX_OMARCHY_DRAFT_SPECIAL_ROWS"]
    )
    if args.vocab - base_rows < need:
        ap.error("vocab too small for the requested tail workload")

    mx.random.seed(args.seed)
    if args.quant:
        wf = mx.random.normal((args.vocab, args.hidden))
        wq, scales, biases = mx.quantize(wf, group_size=64, bits=4)
        head = nn.QuantizedLinear(
            args.hidden, args.vocab, bias=False, group_size=64, bits=4
        )
        head["weight"] = wq
        head["scales"] = scales
        head["biases"] = biases
    else:
        head = nn.Linear(args.hidden, args.vocab, bias=False)
        head.weight = mx.random.normal((args.vocab, args.hidden))
    x = mx.random.normal((1, args.hidden))
    mx.eval(head["weight"], x)

    # Fresh-id pool: everything outside the lead+special base, same order
    # for both arms.
    lead = int(ENV_BASE["MLX_OMARCHY_DRAFT_LEAD_ROWS"])
    special = int(ENV_BASE["MLX_OMARCHY_DRAFT_SPECIAL_ROWS"])
    seen = set(range(lead)) | set(range(args.vocab - special, args.vocab))
    cand_ids = [i for i in range(args.vocab) if i not in seen][: need + 16]

    commit = subprocess.run(
        ["git", "rev-parse", "HEAD"], capture_output=True, text=True, cwd=REPO
    ).stdout.strip()
    prov = installed_provenance()
    print(
        json.dumps(
            {
                "provenance": {
                    "commit": commit,
                    "mlx": prov.get("mx_version") or prov.get("dist_version"),
                    "binaries_verified": prov.get("verified"),
                },
                "config": vars(args),
            }
        )
    )

    legs = []
    for arm in leg_plan(args.cycles):
        row = run_leg(
            arm, mx, head, x, cand_ids,
            args.rounds, args.ids_per_round, args.tail,
        )
        legs.append((arm, row))

    rings = [r for a, r in legs if a == "ring"]
    cats = [r for a, r in legs if a == "concat"]
    parity = all(check_parity(r, c) for r in rings for c in cats)
    summary = summarize(legs)
    summary["parity_bit_exact"] = parity
    print(json.dumps({"bench": "draft-shortlist-tail", **summary}, indent=2))
    if not parity:
        print("PARITY FAILURE: ring and concat arms diverged", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
