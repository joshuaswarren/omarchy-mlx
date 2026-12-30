"""Gemma-4 decode: what follows each width-1536 norm, by buffers, and what the norm-add-norm steps cost."""
import collections
import json
import statistics as st
import sys

for path in sys.argv[1:]:
    subs = collections.defaultdict(list)
    for line in open(path):
        d = json.loads(line)
        if d["k"] == "kn":
            names = d["names"]
        elif d["k"] == "d":
            subs[d["s"]].append(d)
    tot = collections.Counter(names[d["e"]] for v in subs.values() for d in v)
    print(f"== {path}: check FastRmsNormBF16 {tot['FastRmsNormBF16']}, BinaryVecBF16 {tot['BinaryVecBF16']}")
    toks = [v for v in subs.values() if len(v) == 1487]
    rows, follow = [], collections.Counter()
    for v in toks:
        nm = [names[d["e"]] for d in v]
        dur = [max(0, d["t1"] - d["t0"]) for d in v]
        out = [d["b"][-1][0] for d in v]
        is_norm = [k == "FastRmsNormBF16" and d["n"] == 1536 for k, d in zip(nm, v)]

        def reader(i):
            for j in range(i + 1, min(i + 40, len(v))):
                if out[i] in [b[0] for b in v[j]["b"][:-1]]:
                    return j
                if out[j] == out[i]:
                    return None
            return None

        tri, pair, used = [], [], set()
        for i in range(len(v)):
            if not is_norm[i]:
                continue
            j = reader(i)
            k = reader(j) if j is not None else None
            follow[(nm[j] if j is not None else "-", v[j]["op"] if j is not None else 0, v[j]["n"] if j is not None else 0, nm[k] if k is not None else "-")] += 1
            if j is None or not nm[j].startswith("Binary") or v[j]["n"] != 1536:
                continue
            if k is not None and is_norm[k]:
                tri.append((i, j, k)); used |= {i, j, k}
            else:
                pair.append((i, j))
        pair = [p for p in pair if not used & set(p)]
        s = lambda g: sum(dur[x] for t in g for x in t)
        b = lambda g: sum(v[x]["bar"] for t in g for x in t)
        rows.append((sum(dur), len(tri), s(tri), len(pair), s(pair), sum(is_norm), sum(d for d, n in zip(dur, is_norm) if n), b(tri), b(pair), sum(d["bar"] for d in v), st.median([dur[t[0]] + dur[t[1]] + dur[t[2]] for t in tri] or [0])))
    m = [st.median(r[c] for r in rows) for c in range(len(rows[0]))]
    print(f"   {len(toks)} tokens, median GPU time {m[0] / 1e6:.2f} ms, norms at 1536: {m[5]:.0f} = {100 * m[6] / m[0]:.1f}%")
    print(f"   norm-add-norm: {m[1]:.0f} per token, {100 * m[2] / m[0]:.1f}% of GPU time, {100 * 3 * m[1] / 1487:.1f}% of dispatches, {100 * m[7] / m[9]:.1f}% of barriers, median {m[10] / 1e3:.1f} us each")
    print(f"   norm-add without a norm behind: {m[3]:.0f} per token, {100 * m[4] / m[0]:.1f}% of GPU time, {100 * 2 * m[3] / 1487:.1f}% of dispatches, {100 * m[8] / m[9]:.1f}% of barriers")
    for k, n in follow.most_common(7):
        print(f"   {n / len(toks):6.1f} per token: norm -> {k[0]} (op {k[1]}, n {k[2]}) -> {k[3]}")
