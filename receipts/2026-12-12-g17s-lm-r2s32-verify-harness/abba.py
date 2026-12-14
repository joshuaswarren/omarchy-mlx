"""Interleaved ABBA runner: alternates env arms across legs, each leg is one
score_bench.py process. Usage:
  python abba.py --model M --prompts P --outdir D [--pairs 4]
    --arm 'NAME:ENV=val,ENV=val' --arm 'NAME2:ENV=val'
  Arms run in order; within each pair, leg order alternates (A B B A ...).
"""
import argparse, json, os, statistics, subprocess, sys, time

p = argparse.ArgumentParser()
p.add_argument("--model", required=True)
p.add_argument("--prompts", required=True)
p.add_argument("--outdir", required=True)
p.add_argument("--pairs", type=int, default=4)
p.add_argument("--arm", action="append", required=True)
p.add_argument("--decode-new", type=int, default=64)
p.add_argument("--decode-limit", type=int, default=5)
p.add_argument("--decode-passes", type=int, default=2)
p.add_argument("--pf-tokens", type=int, default=512)
p.add_argument("--pf-reps", type=int, default=5)
a = p.parse_args()

here = os.path.dirname(os.path.abspath(__file__))
os.makedirs(a.outdir, exist_ok=True)

arms = []
for spec in a.arm:
    name, _, envstr = spec.partition(":")
    env = dict(os.environ)
    for kv in envstr.split(","):
        if kv.strip():
            k, _, v = kv.partition("=")
            env[k.strip()] = v.strip()
    arms.append((name, env))
assert len(arms) == 2, "exactly two arms (A vs B)"

def leg_order(npairs):
    # pair i: (A,B) if i even else (B,A) -> A B B A A B B A for 4 pairs
    seq = []
    for i in range(npairs):
        seq += [(0, i), (1, i)] if i % 2 == 0 else [(1, i), (0, i)]
    return seq

results = {0: [], 1: []}
digests = {0: set(), 1: set()}
for arm_i, pair_i in leg_order(a.pairs):
    name, env = arms[arm_i]
    out = os.path.join(a.outdir, f"leg_p{pair_i}_{name}.json")
    cmd = [sys.executable, os.path.join(here, "score_bench.py"),
           "--model", a.model, "--prompts", a.prompts,
           "--label", name, "--out", out,
           "--decode-new", str(a.decode_new), "--decode-limit", str(a.decode_limit),
           "--decode-passes", str(a.decode_passes),
           "--pf-tokens", str(a.pf_tokens), "--pf-reps", str(a.pf_reps)]
    t0 = time.time()
    r = subprocess.run(cmd, env=env, capture_output=True, text=True)
    if r.returncode != 0:
        print(f"LEG FAIL {name}: {r.stdout[-500:]}\n{r.stderr[-800:]}", flush=True)
        results[arm_i].append(None)
        continue
    d = json.load(open(out))
    results[arm_i].append(d)
    digests[arm_i].add(d["decode_digest"])
    print(f"leg p{pair_i} {name}: dec {d['decode_tok_s']['median']:.2f} pf {d['prefill_tok_s']['median']:.2f} ({time.time()-t0:.0f}s)", flush=True)

def med(arm, key):
    v = [d[key]["median"] for d in results[arm] if d]
    return statistics.median(v) if v else float("nan"), v

summary = {"model": a.model, "pairs": a.pairs,
           "arms": [arms[0][0], arms[1][0]], "legs": {}}
for arm_i in (0, 1):
    dm, dl = med(arm_i, "decode_tok_s")
    pm, pl = med(arm_i, "prefill_tok_s")
    summary["legs"][arms[arm_i][0]] = {"decode_median": round(dm, 3), "decode_legs": dl,
                                       "prefill_median": round(pm, 3), "prefill_legs": pl,
                                       "digests": sorted(digests[arm_i])}
a_dec = summary["legs"][arms[0][0]]["decode_median"]
b_dec = summary["legs"][arms[1][0]]["decode_median"]
a_pf = summary["legs"][arms[0][0]]["prefill_median"]
b_pf = summary["legs"][arms[1][0]]["prefill_median"]
summary["delta"] = {"decode_pct": round((b_dec - a_dec) / a_dec * 100, 2),
                    "prefill_pct": round((b_pf - a_pf) / a_pf * 100, 2),
                    "digest_match": digests[0] == digests[1]}
# per-pair wins for B (uses positional pairing)
wins = sum(1 for i in range(a.pairs)
           if len(results[0]) > i and len(results[1]) > i and results[0][i] and results[1][i]
           and results[1][i]["decode_tok_s"]["median"] > results[0][i]["decode_tok_s"]["median"])
summary["delta"]["pair_wins_B"] = wins
json.dump(summary, open(os.path.join(a.outdir, "summary.json"), "w"), indent=1)
print(json.dumps(summary["delta"]))
