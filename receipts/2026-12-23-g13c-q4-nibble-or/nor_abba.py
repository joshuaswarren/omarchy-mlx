#!/usr/bin/env python3
"""Matched greedy-decode A/B in one process: same wheel, same loaded weights.

A = every flag 0 (the kernels main runs), B = every flag 1 (the twins); NOR_FLAG names the flags, comma separated.
Derived from worker-j6-w14's rn_abba.py.
Test blocks alternate A B B A and B A A B, null blocks do the same with A' = A, so no arm keeps
the inner places of a block. First, short traced legs in the order A B A B must show the right
kernel in each arm: a cached fold plan could otherwise hide the switch.
"""
import argparse, collections, hashlib, json, os, random, re, statistics as st, sys, tempfile, time

FLAGS = os.environ["NOR_FLAG"].split(",")
# Kernel ids that must not run in either arm (twins of a family this run leaves alone).
ABSENT = [int(v) for v in os.environ.get("NOR_ABSENT", "").split(",") if v]


def set_arm(name):
    for flag in FLAGS:
        os.environ[flag] = "0" if name == "A" else "1"


def pct(v, p):
    v = sorted(v)
    return v[int(round(p * (len(v) - 1)))]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--tokens", type=int, default=128)
    ap.add_argument("--skip", type=int, default=16)
    ap.add_argument("--blocks", type=int, default=16)
    ap.add_argument("--null-blocks", type=int, default=8)
    ap.add_argument("--prompt", default="Explain how a lighthouse works.")
    ap.add_argument("--pairs", required=True, help="old:new kernel ids, comma separated; every pair must be on the route")
    ap.add_argument("--json", required=True)
    args = ap.parse_args()
    kp = [tuple(int(v) for v in p.split(":")) for p in args.pairs.split(",")]

    set_arm("A")
    import mlx.core as mx
    import mlx_lm
    from mlx_lm.generate import generate_step

    model, tok = mlx_lm.load(args.model)
    ids = mx.array(tok.encode(args.prompt))

    def leg(arm, n):
        set_arm(arm)
        out, stamps = [], []
        for token, _ in generate_step(ids, model, max_tokens=n):
            stamps.append(time.perf_counter_ns())
            out.append(int(token))
        mx.synchronize()
        return out, [(b - a) / 1e6 for a, b in zip(stamps, stamps[1:])]

    def route(arm):
        """Kernel ids dispatched by a short leg of this arm."""
        sys.stderr.flush()
        saved = os.dup(2)
        with tempfile.TemporaryFile() as f:
            os.dup2(f.fileno(), 2)
            os.environ["MLX_OMARCHY_TRACE_DISPATCH"] = "1"
            try:
                out, _ = leg(arm, 8)
            finally:
                os.environ.pop("MLX_OMARCHY_TRACE_DISPATCH", None)
                sys.stderr.flush()
                os.dup2(saved, 2)
                os.close(saved)
            f.seek(0)
            c = collections.Counter(re.findall(rb"kernel=(\d+)", f.read()))
        return out, {k: c[str(k).encode()] for p in kp + [ABSENT] for k in p}

    print("mlx", mx.__version__, mx.__file__)
    print("mlx_lm", mlx_lm.__version__, "device", mx.device_info().get("device_name"))
    ok = True
    for arm in "ABAB":
        out, n = route(arm)
        good = all((n[o] > 0 and n[w] == 0) if arm == "A" else (n[w] > 0 and n[o] == 0) for o, w in kp) and not any(n[k] for k in ABSENT)
        ok &= good
        print(f"ROUTE {arm} {n} {'ok' if good else 'WRONG'} ids {out}")
    if not ok:
        print("ROUTE-FAIL")
        return 1

    ref, _ = leg("A", args.tokens)
    leg("B", args.tokens)
    result = {"mlx": mx.__version__, "model": args.model, "tokens": args.tokens, "skip": args.skip, "legs": [],
              "ids": hashlib.sha256(json.dumps(ref).encode()).hexdigest()}
    bad = 0
    gains, blocks, base = {"null": [], "test": []}, {"null": [], "test": []}, []

    def block(kind, i):
        """One block; gain = time of the A places over time of the B places."""
        nonlocal bad
        order = "ABBA" if i % 2 == 0 else "BAAB"
        ms = []
        for place in order:
            arm = place if kind == "test" else "A"
            out, steps = leg(arm, args.tokens)
            bad += out != ref
            ms.append(st.fmean(steps[args.skip:]))
            result["legs"].append({"kind": kind, "block": i, "place": place, "arm": arm, "mean_ms": ms[-1],
                                   "median_ms": st.median(steps[args.skip:]), "ids_ok": out == ref})
            if arm == "A":
                base.append(ms[-1])
        for x, y in ((0, 1), (3, 2)):
            a, b = (x, y) if order[x] == "A" else (y, x)
            gains[kind].append(ms[a] / ms[b] - 1)
        blocks[kind].append(sum(m for m, p in zip(ms, order) if p == "A") / sum(m for m, p in zip(ms, order) if p == "B") - 1)

    for i in range(max(args.blocks, args.null_blocks)):
        if i < args.blocks:
            block("test", i)
        if i < args.null_blocks:
            block("null", i)
    result["gains"], result["blocks"] = gains, blocks
    print(f"BASE median {st.median(base):.4f} ms/token = {1000 / st.median(base):.2f} tok/s")
    for kind, g in gains.items():
        if g:
            print(f"{kind.upper():4s} pairs {len(g)} median gain {100 * st.median(g):+.3f}% p10 {100 * pct(g, .1):+.3f}% "
                  f"p90 {100 * pct(g, .9):+.3f}% faster {sum(x > 0 for x in g)}/{len(g)} | block mean {100 * st.fmean(blocks[kind]):+.3f}%")
    print("FLAGS", ",".join(FLAGS))
    for kind, b in blocks.items():
        if b:
            rng = random.Random(0)
            means = sorted(st.fmean(rng.choices(b, k=len(b))) for _ in range(10000))
            print(f"{kind.upper():4s} blocks {len(b)} mean {100 * st.fmean(b):+.3f}% bootstrap 95% [{100 * means[249]:+.3f}%, {100 * means[9749]:+.3f}%]")
    print(f"IDS {'identical in every leg' if not bad else f'MISMATCH in {bad} legs'} {result['ids'][:16]}")
    with open(args.json, "w") as fh:
        json.dump(result, fh)
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
