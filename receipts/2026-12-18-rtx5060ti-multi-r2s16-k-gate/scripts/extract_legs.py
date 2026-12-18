"""Extract the compact data files from the raw per-leg logs of the A/B runs.

Reads three raw directories (the isolated A/B for the dense and small hybrid models, the isolated A/B for the 9B, and the
env-sweep screen) and writes data/legs.jsonl and data/parity.jsonl. The raw logs carry local paths, so only these extracts are
committed. Usage: extract_legs.py ABBA_DIR ABBA_9B_DIR SCREEN_DIR OUT_DIR"""
import glob
import json
import os
import re
import sys


def read(path):
    with open(path, encoding="utf-8", errors="replace") as fh:
        return fh.read()


def leg_row(path, model, ctx, tag, arm, kind):
    txt = read(path)
    t = re.search(r"decode ([0-9.]+) tok/s over (\d+) tokens", txt)
    g = re.search(r"generated_ids sha256:([0-9a-f]{12})", txt)
    dev = re.search(r'"device": "([^"]+)"', txt)
    ver = re.search(r"verified=(\w+)", txt)
    return {"kind": kind, "model": model, "ctx": ctx, "leg": tag, "arm": arm,
            "tok_s": float(t.group(1)) if t else None, "tokens": int(t.group(2)) if t else None,
            "ids12": g.group(1) if g else None, "device": dev.group(1) if dev else None,
            "provenance": ver.group(1) if ver else None}


def main():
    abba, abba9, screen, out = sys.argv[1:5]
    os.makedirs(out, exist_ok=True)
    legs, parity = [], []
    for d in (abba, abba9):
        for f in sorted(glob.glob(f"{d}/abba-*-leg*-*.log")):
            m = re.search(r"abba-(.+)-ctx(\d+)-leg(\w+)-([AC])\.log", f)
            assert m, f
            row = leg_row(f, m.group(1), int(m.group(2)), m.group(3), m.group(4), "abba")
            if row["tok_s"] is not None:
                legs.append(row)
        for f in sorted(glob.glob(f"{d}/parity-*-A.json")):
            m = re.search(r"parity-(.+)-ctx(\d+)-A\.json", f)
            assert m, f
            for arm in "AC":
                p = json.loads(read(f"{d}/parity-{m.group(1)}-ctx{m.group(2)}-{arm}.json"))
                parity.append({"model": m.group(1), "ctx": int(m.group(2)), "arm": arm, "prompt_tokens": p["prompt_tokens"],
                               "n": p["n"], "ids_sha": p["ids_sha"], "steps": p["steps"]})
    for f in sorted(glob.glob(f"{screen}/leg*-ctx*-*.log"), key=lambda p: int(re.search(r"leg(\d+)-", p).group(1))):
        m = re.search(r"leg(\d+)-ctx(\d+)-([ABC])\.log", f)
        assert m, f
        row = leg_row(f, "Qwen3-4B-4bit", int(m.group(2)), m.group(1), m.group(3), "screen")
        if row["tok_s"] is not None:
            legs.append(row)
    with open(f"{out}/legs.jsonl", "w", encoding="utf-8") as fh:
        for r in legs:
            fh.write(json.dumps(r) + "\n")
    with open(f"{out}/parity.jsonl", "w", encoding="utf-8") as fh:
        for r in parity:
            fh.write(json.dumps(r) + "\n")
    print(f"legs={len(legs)} parity_cells={len(parity)}")


main()
