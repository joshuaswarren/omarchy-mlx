"""Table of the prefill-step ladder from the per-rung JSON files: median prompt tok/s of the reps, ratio to step 64, allocator peak,
and the first-token logprob and greedy-id digests."""
import json
import statistics
import sys
from pathlib import Path

d = Path(sys.argv[1])
for model in ("Qwen3-8B-4bit", "Qwen3-14B-4bit"):
    rows = {}
    for p in d.glob(f"rung-{model}-*.json"):
        r = json.loads(p.read_text())
        rows[r["step"]] = r
    if not rows:
        continue
    base = statistics.median(x["prompt_tps"] for x in rows["64"]["rows"])
    print(f"\n{model} (2048-token prompt, 3 reps per rung)")
    print(f"{'step':>8} {'median tok/s':>13} {'vs step 64':>11} {'peak GiB':>9}  first-token logprobs   greedy ids")
    for step in ("default", "64", "128", "256", "512"):
        if step not in rows:
            continue
        r = rows[step]
        tps = statistics.median(x["prompt_tps"] for x in r["rows"])
        lp = {x["first_logprobs_sha16"] for x in r["rows"]}
        ids = {x["ids_sha16"] for x in r["rows"]}
        print(f"{step:>8} {tps:>13.2f} {tps / base:>10.3f}x {r['peak_gib']:>9}  {','.join(sorted(lp)):>20}   {','.join(sorted(ids))}")
