"""Parity and ABBA summary for the batch-work A/B (A shipped row, B = MLX_OMARCHY_BATCH_WORK=30000). Usage: abba_table_d.py ABBA_DIR"""
import glob
import json
import re
import statistics
import sys

d = sys.argv[1]
MODELS = ["Qwen3-4B-4bit", "Qwen3.8-9B-mlx-4Bit", "Qwen3.5-2B-MLX-4bit", "qwen35-0.8b-4bit"]


def load(path):
    with open(path, encoding="utf-8") as fh:
        return json.load(fh)


print("=== PARITY: full float32 logprob vector hashed at every decode step, arm A vs arm B")
for m in MODELS:
    for ctx in (512, 2048):
        if not glob.glob(f"{d}/parity-{m}-ctx{ctx}-A.json"):
            print(f"{m:22s} ctx{ctx:<5d} NO DATA (run failed)")
            continue
        a = load(f"{d}/parity-{m}-ctx{ctx}-A.json")
        c = load(f"{d}/parity-{m}-ctx{ctx}-B.json")
        same = sum(1 for x, y in zip(a["steps"], c["steps"]) if x == y)
        first = next((i for i, (x, y) in enumerate(zip(a["steps"], c["steps"])) if x != y), None)
        print(f"{m:22s} ctx{ctx:<5d} prompt_tokens={a['prompt_tokens']:<5d} steps={a['n']}/{c['n']} "
              f"identical_steps={same} first_diff={first} ids_equal={a['ids_sha'] == c['ids_sha']}")

print()
print("=== ABBA: 12 interleaved legs per cell after one discarded warm leg (A B B A B A A B A B B A)")
allrows = {}
for f in glob.glob(f"{d}/abba-*-leg*-*.log"):
    mm = re.search(r"abba-(.+)-ctx(\d+)-leg(\w+)-([AB])\.log", f)
    model, ctx, tag, arm = mm.group(1), int(mm.group(2)), mm.group(3), mm.group(4)
    with open(f, encoding="utf-8", errors="replace") as fh:
        txt = fh.read()
    t = re.search(r"decode ([0-9.]+) tok/s over (\d+) tokens", txt)
    g = re.search(r"generated_ids sha256:([0-9a-f]{12})", txt)
    dev = re.search(r'"device": "([^"]+)"', txt)
    allrows.setdefault((model, ctx), []).append(
        (tag, arm, float(t.group(1)) if t else None, g.group(1) if g else None, dev.group(1) if dev else "?"))
for m in MODELS:
    for ctx in (512, 2048):
        rows = allrows[(m, ctx)]
        if not any(r[2] for r in rows):
            print(f"{m:22s} ctx{ctx:<5d} NO DATA (all legs failed)")
            continue
        meas = sorted([r for r in rows if r[0] != "warm"], key=lambda r: int(r[0]))
        A = [r[2] for r in meas if r[1] == "A"]
        C = [r[2] for r in meas if r[1] == "B"]
        ma, mc = statistics.median(A), statistics.median(C)
        digests = {r[3] for r in rows}
        sep = "B legs all above A legs" if min(C) > max(A) else ("A legs all above B legs" if min(A) > max(C) else "legs overlap")
        # paired by adjacency in the interleave: (leg1,leg2) (leg3,leg4) ... are A/C neighbours
        pr = []
        for i in range(0, len(meas), 2):
            x, y = meas[i], meas[i + 1]
            a_v = x[2] if x[1] == "A" else y[2]
            c_v = x[2] if x[1] == "B" else y[2]
            pr.append(c_v / a_v)
        wins = sum(1 for r in pr if r > 1)
        print(f"{m:22s} ctx{ctx:<5d} A med {ma:7.2f}  B med {mc:7.2f}  B/A {mc / ma:.4f} ({100 * (mc / ma - 1):+.2f}%)  "
              f"nA={len(A)} nC={len(C)}  pairs B>A {wins}/{len(pr)}  pair B/A min {min(pr):.4f} max {max(pr):.4f}  {sep}  ids={sorted(digests)}  dev={rows[0][4]}")
        print(f"   A legs {sorted(A)}")
        print(f"   B legs {sorted(C)}")
