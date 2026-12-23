"""Per-step full float32 logprob hash comparison, arm N (base wheel) vs arm A3 (prefill-3000 wheel).
Reads parity-<model>-ctx<ctx>-{N,A3}.json (parity.py output). Usage: parity_table.py DIR"""
import glob
import json
import re
import sys

d = sys.argv[1]
cells = sorted({re.match(r".*/parity-(.+)-(ctx\d+)-BB\.json$", p).groups() for p in glob.glob(f"{d}/parity-*-ctx*-BB.json")})
for model, ctx in cells:
    with open(f"{d}/parity-{model}-{ctx}-BB.json", encoding="utf-8") as f:
        a = json.load(f)
    try:
        with open(f"{d}/parity-{model}-{ctx}-BF.json", encoding="utf-8") as f:
            b = json.load(f)
    except FileNotFoundError:
        print(f"{model:22s} {ctx:8s} NO BF DATA")
        continue
    same = sum(1 for x, y in zip(a["steps"], b["steps"]) if x == y)
    first = next((i for i, (x, y) in enumerate(zip(a["steps"], b["steps"])) if x != y), None)
    print(f"{model:22s} {ctx:8s} prompt_tokens={a['prompt_tokens']:<5d} steps={a['n']}/{b['n']} identical_steps={same} "
          f"first_diff={first} ids_equal={a['ids_sha'] == b['ids_sha']}")
