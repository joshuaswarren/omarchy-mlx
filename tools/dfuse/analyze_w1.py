#!/usr/bin/env python3
"""DispatchFuse W1 census: per-token decode dispatch classes from
MLX_OMARCHY_GPU_PROFILE NDJSON streams.

Usage: analyze_w1.py <dir-with-prof-*.ndjson> <repo-compute.h> [model-tag ...]

Outputs per stream:
  - total dispatches, submissions
  - per-token dispatch count via d512-vs-d64 slope (same protocol)
  - class table for the steady tail (count/token, us/token, bar%)
  - the in-order single-token dispatch sequence (last steady token)
  - KV_DIRECT on/off dispatch delta at d64
"""
import json, math, re, sys, glob, hashlib
from collections import Counter, defaultdict

def kernel_names(compute_h):
    src = open(compute_h).read()
    m = re.search(r"enum class ComputeKernel[^{]*\{(.*?)\n\};", src, re.S)
    body = m.group(1)
    names = []
    for line in body.splitlines():
        line = line.split("//")[0].strip().rstrip(",")
        if not line or "=" in line:
            continue
        names.append(line)
    return names

def load(path):
    ev = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if not line.startswith('{"k":"d"'):
                continue
            try:
                ev.append(json.loads(line))
            except json.JSONDecodeError:
                pass  # truncated tail line
    return ev

def classes(events, per):
    tail = events[-per * 12:] if per else events
    cls = defaultdict(lambda: [0, 0.0, [], 0])
    order = []
    bad_time = 0
    for r in tail:
        # A damaged t0/t1 (NaN/inf JSON literal, end before start, a number
        # too large to float, non-numeric text, a missing key) leaves the
        # record out of the time totals only: the dispatch still counts and
        # keeps its place in `order`, so one garbled line cannot shift every
        # later dispatch out of its token's slot. Grid fields read with
        # .get() defaults — a garbled line can carry any scalar.
        ns = None
        t0, t1 = r.get("t0"), r.get("t1")
        if t0 is not None and t1 is not None:
            try:
                ns = float(t1) - float(t0)
            except (TypeError, ValueError, OverflowError):
                ns = None
        if ns is not None and not (math.isfinite(ns) and ns >= 0):
            ns = None
        raw_b = r.get("b")
        nb = len(raw_b) if isinstance(raw_b, (list, tuple)) else (1 if raw_b else 0)
        key = (r.get("p"), r.get("e"), r.get("gx"), r.get("gy"),
               r.get("gz"), nb)
        c = cls[key]
        c[0] += 1
        if ns is not None:
            c[1] += ns / 1000.0
            c[2].append(ns / 1000.0)
        else:
            bad_time += 1
        c[3] += 1 if r.get("bar") else 0
        order.append(key)
    return cls, order, bad_time

def main():
    d, compute_h = sys.argv[1], sys.argv[2]
    names = kernel_names(compute_h)
    streams = {}
    for p in sorted(glob.glob(f"{d}/prof-*.ndjson")):
        tag = p.split("prof-")[1].replace(".ndjson", "")
        streams[tag] = load(p)
    for tag, ev in streams.items():
        print(f"\n== {tag}: dispatches={len(ev)} subs={len(set(r['s'] for r in ev))}")

    # per-token slope from matching d512/d64 pairs
    for model in ("2b", "4b", "9b"):
        a, b = streams.get(f"{model}-d64"), streams.get(f"{model}-d512")
        if a and b:
            per = (len(b) - len(a)) / (512 - 64)
            print(f"\n== {model}: per-token dispatches (slope) = {per:.2f}")
            cls, order, bad_time = classes(b, int(round(per)))
            tot = sum(c[0] for c in cls.values())
            print(f"   class table (tail {int(round(per))*12} dispatches, sum/tok={tot/12:.1f}):")
            if bad_time:
                print(f"   {bad_time} record(s) with an unusable t0/t1 kept "
                      "in the census and order, excluded from the times")
            for key, (cnt, tot_us, times, nb) in sorted(cls.items(), key=lambda kv: -kv[1][1]):
                times.sort()
                kn = names[key[1]] if isinstance(key[1], int) and 0 <= key[1] < len(names) else f"enum{key[1]}"
                med = times[len(times) // 2] if times else 0.0
                print(f"   {cnt/12:6.1f}/tok {tot_us/12:8.1f}us/tok med={med:6.1f}us "
                      f"bar={100*nb/cnt:3.0f}%  {key[0]} | {kn} gx={key[2]},{key[3]},{key[4]} binds={key[5]}")
            # periodicity: block signatures of one token each
            pt = int(round(per))
            sigs = []
            for i in range(0, len(order) - pt + 1, pt):
                sigs.append(hashlib.md5(repr(order[i:i+pt]).encode()).hexdigest()[:8])
            print(f"   block sigs ({pt} each): {sigs}")
            # single-token in-order listing (last complete token)
            print(f"   == last-token in-order sequence (first 90 of {pt}):")
            for key in order[-pt:][:90]:
                kn = names[key[1]] if isinstance(key[1], int) and 0 <= key[1] < len(names) else f"enum{key[1]}"
                print(f"     {key[0]} | {kn} gx={key[2]}")

    # KV_DIRECT delta at d64
    for model in ("2b", "4b", "9b"):
        on, off = streams.get(f"{model}-d64"), streams.get(f"{model}-d64-kvoff")
        if on and off:
            print(f"\n== {model} KV_DIRECT delta d64: on={len(on)} off={len(off)} delta={len(off)-len(on)} "
                  f"({(len(off)-len(on))/64:.2f}/decode-token incl warmup+prefill diff)")

if __name__ == "__main__":
    main()
