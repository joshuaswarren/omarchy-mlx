"""Regenerate every table in the receipt from data/legs.jsonl and data/parity.jsonl. Usage: summarize.py DATA_DIR"""
import json
import statistics
import sys

DATA = sys.argv[1]
MODELS = [("Qwen3.5-2B-MLX-4bit", 2048), ("Qwen3-4B-4bit", 2560), ("Qwen3.8-9B-mlx-4Bit", 4096)]


def rows(name):
    with open(f"{DATA}/{name}", encoding="utf-8") as fh:
        return [json.loads(ln) for ln in fh if ln.strip()]


def main():
    legs, parity = rows("legs.jsonl"), rows("parity.jsonl")
    print("PARITY: sha256 of each step's full float32 logprob vector, arm A vs arm C, 128 greedy decode steps")
    print(f"{'model':22s} {'K':>5s} {'ctx':>5s} {'prompt':>7s} {'steps':>6s} {'identical':>10s} {'ids equal':>10s}")
    for model, k in MODELS:
        for ctx in (512, 2048):
            a = next(p for p in parity if (p["model"], p["ctx"], p["arm"]) == (model, ctx, "A"))
            c = next(p for p in parity if (p["model"], p["ctx"], p["arm"]) == (model, ctx, "C"))
            same = sum(1 for x, y in zip(a["steps"], c["steps"]) if x == y)
            print(f"{model:22s} {k:5d} {ctx:5d} {a['prompt_tokens']:7d} {a['n']:6d} {same:7d}/{c['n']:<3d} {str(a['ids_sha'] == c['ids_sha']):>10s}")
    print()
    print("ABBA: 12 interleaved legs per cell after one discarded warm leg (A C C A C A A C A C C A); C = MLX_OMARCHY_MULTI_R2S16=0")
    print(f"{'model':22s} {'K':>5s} {'ctx':>5s} {'A med':>8s} {'C med':>8s} {'C/A':>7s} {'pair min':>9s} {'pair max':>9s}  separation")
    for model, k in MODELS:
        for ctx in (512, 2048):
            cell = sorted((r for r in legs if r["kind"] == "abba" and (r["model"], r["ctx"]) == (model, ctx) and r["leg"] != "warm"),
                          key=lambda r: int(r["leg"]))
            a = [r["tok_s"] for r in cell if r["arm"] == "A"]
            c = [r["tok_s"] for r in cell if r["arm"] == "C"]
            pairs = []
            for i in range(0, len(cell), 2):
                x, y = cell[i], cell[i + 1]
                pairs.append((x if x["arm"] == "C" else y)["tok_s"] / (x if x["arm"] == "A" else y)["tok_s"])
            ma, mc = statistics.median(a), statistics.median(c)
            sep = "all C above all A" if min(c) > max(a) else "all A above all C" if min(a) > max(c) else "legs overlap"
            digests = {r["ids12"] for r in cell}
            print(f"{model:22s} {k:5d} {ctx:5d} {ma:8.2f} {mc:8.2f} {mc / ma:7.4f} {min(pairs):9.4f} {max(pairs):9.4f}  "
                  f"{sep}; n={len(a)}+{len(c)}; one ids digest: {len(digests) == 1}")
    print()
    print("SCREEN (Qwen3-4B-4bit, 2 legs per arm per cell, A default, B R2S8 3M, C R2S16 off): not a claim, it chose the candidate")
    for ctx in (512, 2048):
        cell = [r for r in legs if r["kind"] == "screen" and r["ctx"] == ctx]
        med = {arm: statistics.median(r["tok_s"] for r in cell if r["arm"] == arm) for arm in "ABC"}
        print(f"ctx{ctx}: A {med['A']:.2f}  B {med['B']:.2f} ({med['B'] / med['A'] - 1:+.2%})  C {med['C']:.2f} ({med['C'] / med['A'] - 1:+.2%})")


main()
