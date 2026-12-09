#!/usr/bin/env python3
"""Command-buffer GPU spans in the decode window of a buffer-mode GPU profile.

Reads the profile JSONL (MLX_OMARCHY_GPU_PROFILE with MLX_OMARCHY_GPU_PROFILE_DISPATCH=0: one "b" record per
command buffer, GPU ticks t0/t1 in ns) and the markers JSONL from mtp_profile.py. Buffers whose host time "t" lies
between the first "tok" marker and "decode_done" count. Prints buffers per token and the GPU span percentiles.
"""
import json
import sys


def main():
    profile, markers = sys.argv[1], sys.argv[2]
    with open(markers, encoding="utf-8") as f:
        marks = [json.loads(line) for line in f]
    toks = [m["t"] for m in marks if m["p"] == "tok"]
    done = next(m["t"] for m in marks if m["p"] == "decode_done")
    t_start = toks[0]
    spans = []
    with open(profile, encoding="utf-8") as f:
        for line in f:
            if not line.startswith('{"k":"b"'):
                continue
            b = json.loads(line)
            if t_start <= b["t"] <= done:
                spans.append((b["t1"] - b["t0"]) / 1e6)
    if not spans:
        sys.exit("no command buffers in the decode window")
    spans.sort()
    n_tok = len(toks) - 1
    pick = lambda p: spans[min(len(spans) - 1, int(p * (len(spans) - 1) + 0.5))]
    print(f"decode window: {n_tok} tokens, {len(spans)} command buffers, {len(spans) / n_tok:.2f} per token")
    print(f"GPU span ms: p50 {pick(0.5):.2f} p90 {pick(0.9):.2f} p99 {pick(0.99):.2f} max {spans[-1]:.2f}")
    print(f"GPU busy per token ms: {sum(spans) / n_tok:.2f}; wall per token ms: {(toks[-1] - toks[0]) / n_tok / 1e6:.2f}")


if __name__ == "__main__":
    main()
