#!/usr/bin/env python3
# Same-wheel flag ABBA for the NVFP4/MXFP4 gather decode lanes table on
# parts whose default is still the W2 path (G14C M2 Max, gfx1201 RX 9070).
# Arms differ only in MLX_OMARCHY_GATHER_NVFP4_LANES; every leg hashes every
# output and digests must match across arms (lane count changes column
# parallelism, never the per-output K accumulation order).
import argparse
import json
import os
import subprocess
import sys
import tempfile

CASES = [
    # name, layers(NL), L, format, swiglu
    ("nv_L1_gu_swiglu", 48, 1, "nvfp4", True),
    ("nv_L1_dn_plain",  48, 1, "nvfp4", False),
    ("mx_L1_gu_plain",  48, 1, "mxfp4", False),
    ("mx_L1_dn_plain",  48, 1, "mxfp4", False),
    ("nv_L4_gu_swiglu", 48, 4, "nvfp4", True),
    ("nv_L4_dn_plain",  48, 4, "nvfp4", False),
    ("nv_L6_gu_swiglu", 48, 6, "nvfp4", True),
    ("nv_L6_dn_plain",  48, 6, "nvfp4", False),
    ("nv_L8_gu_swiglu", 48, 8, "nvfp4", True),
    ("nv_L8_dn_plain",  48, 8, "nvfp4", False),
]

CHILD = r"""
import hashlib, json, sys, time
import mlx.core as mx
import numpy as np

sys.path.insert(0, sys.argv[10])
from mlx_provenance import require_match

prov_line = require_match()
info = mx.device_info(mx.gpu)
NL, L, fmt, swiglu, K, N_gu, N_dn, E, seed = (
    int(sys.argv[1]), int(sys.argv[2]), sys.argv[3], sys.argv[4] == "1",
    int(sys.argv[5]), int(sys.argv[6]), int(sys.argv[7]), int(sys.argv[8]),
    int(sys.argv[9]))
rng = np.random.default_rng(seed)
gs = 16 if fmt == "1" else 32  # parent passes nvfp4=1 / mxfp4=0
fmt = "nvfp4" if fmt == "1" else "mxfp4"
# gu case: x (1,1,K) -> (E,N,K) weights; dn case: x (L,1,N_gu) -> (E,N_gu,N_dn).
# Follow the merged G13C receipt harness exactly so numbers are comparable.
TK = L
ws, rhs, xs, lhss = [], [], [], []
for _ in range(NL):
    if swiglu:
        wf = mx.array(rng.normal(0.0, 0.2, (E, N_gu, K)).astype(np.float32)).astype(mx.bfloat16)
        x = mx.array(rng.normal(0.0, 0.5, (1, 1, K)).astype(np.float32)).astype(mx.bfloat16)
        lhs = mx.zeros((TK,), dtype=mx.uint32)
    else:
        wf = mx.array(rng.normal(0.0, 0.2, (E, N_dn, N_gu)).astype(np.float32)).astype(mx.bfloat16)
        x = mx.array(rng.normal(0.0, 0.5, (TK, 1, N_gu)).astype(np.float32)).astype(mx.bfloat16)
        lhs = mx.arange(TK, dtype=mx.uint32)
    wq, sc = mx.quantize(wf, group_size=gs, bits=4, mode=fmt)
    mx.eval(wq, sc, x, lhs)
    ws.append((wq, sc))
    xs.append(x)
    lhss.append(lhs)
    rhs.append(mx.array(rng.choice(E, TK, replace=False).astype(np.uint32)))
mx.eval(*rhs)

def leg_outputs():
    out = []
    for i in range(NL):
        y = mx.gather_qmm(xs[i], ws[i][0], ws[i][1], None,
                          lhs_indices=lhss[i],
                          rhs_indices=rhs[i],
                          transpose=True, group_size=gs, bits=4, mode=fmt)
        if swiglu:
            y = mx.fast.inkling_swiglu_interleaved(y, 7.0, 7.0)
        out.append(y)
    mx.eval(out)
    return out

leg_outputs()  # warmup (compile/caches)
digests, times = {}, {}
for name in ("warm", "leg"):
    t0 = time.perf_counter()
    outs = leg_outputs()
    mx.eval(outs)
    times[name] = (time.perf_counter() - t0) * 1000.0
    for i, y in enumerate(outs):
        digests[f"case{i}"] = hashlib.sha256(np.array(y.view(mx.uint16)).tobytes()).hexdigest()
print("PROV", prov_line, flush=True)
print("DEVICE", json.dumps({
    "device_name": str(info.get("device_name", "")),
    "driver_info": str(info.get("driver_info", "")),
    "api_version": str(info.get("api_version", "")),
}), flush=True)
print("TIME_MS", json.dumps(times), flush=True)
print("DIGESTS", json.dumps(digests, sort_keys=True), flush=True)
"""


def run_child(py, argv, env, scripts_dir):
    with tempfile.TemporaryDirectory(prefix="fp4lanes-") as wd:
        cp = os.path.join(wd, "child.py")
        with open(cp, "w") as f:
            f.write(CHILD)
        r = subprocess.run([py, cp] + [str(x) for x in argv] + [scripts_dir],
                           capture_output=True, text=True, timeout=900, env=env,
                           check=False)
        if r.returncode != 0:
            sys.exit(f"CHILD FAILED rc={r.returncode}\n{r.stdout[-400:]}\n{r.stderr[-400:]}")
        prov = timej = dig = None
        for line in r.stdout.splitlines():
            if line.startswith("PROV "):
                prov = line[len("PROV "):]
            elif line.startswith("TIME_MS "):
                timej = json.loads(line.split(" ", 1)[1])
            elif line.startswith("DIGESTS "):
                dig = json.loads(line.split(" ", 1)[1])
        if prov is None or timej is None or dig is None:
            sys.exit(f"CHILD PARSE FAIL\n{r.stdout[-400:]}")
        dev = None
        for line in r.stdout.splitlines():
            if line.startswith("DEVICE "):
                dev = json.loads(line.split(" ", 1)[1])
        return prov, dev, timej, dig


def median(xs):
    s = sorted(xs)
    return s[len(s) // 2]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--python", default=sys.executable)
    ap.add_argument("--expected-rev", required=True,
                    help="exact wheel rev that mx.__version__ must contain (fail closed)")
    ap.add_argument("--expect-device", required=True)
    ap.add_argument("--device-index", type=int, default=None)
    ap.add_argument("--k", type=int, default=2304)
    ap.add_argument("--n-gu", type=int, default=1536)
    ap.add_argument("--n-dn", type=int, default=640)
    ap.add_argument("--experts", type=int, default=16)
    ap.add_argument("--seed", type=int, default=20261210)
    ap.add_argument("--arms", default="default,8,16",
                    help="comma list: default (unset), 8, 16, 32")
    ap.add_argument("--reps", type=int, default=1, help="timed legs per arm (ABBA = 2*reps interleaved by arm order)")
    ap.add_argument("--cases", default="all", help="'all' or comma list of case names")
    ap.add_argument("--allow-numerics", action="store_true",
                    help="report median timings even when arm digests differ "
                         "(cross-kernel-family comparison); prints per-case "
                         "mismatch summary instead of exiting")
    ap.add_argument("--scripts-dir", default=os.path.join(
        os.path.dirname(os.path.abspath(__file__)), "..", "scripts"))
    a = ap.parse_args()
    scripts_dir = os.path.abspath(a.scripts_dir)

    base_env = dict(os.environ)
    base_env.pop("MLX_OMARCHY_TRACE_DISPATCH", None)
    if a.device_index is not None:
        base_env["MLX_OMARCHY_DEVICE_INDEX"] = str(a.device_index)

    arm_envs = {}
    for arm in a.arms.split(","):
        e = dict(base_env)
        e.pop("MLX_OMARCHY_GATHER_NVFP4_LANES", None)
        if arm != "default":
            e["MLX_OMARCHY_GATHER_NVFP4_LANES"] = arm
        arm_envs[arm] = e

    if a.cases == "all":
        cases = CASES
    else:
        want = set(a.cases.split(","))
        cases = [c for c in CASES if c[0] in want]
        unknown = sorted(want - {c[0] for c in CASES})
        if unknown:
            ap.error(f"unknown case(s) in --cases: {','.join(unknown)} "
                     f"(known: {','.join(c[0] for c in CASES)})")
        if not cases:
            ap.error(f"no known case in --cases {a.cases!r} "
                     f"(known: {','.join(c[0] for c in CASES)})")

    # ABBA: repeat the full arm rotation a.reps times so arms interleave in time.
    results = {arm: {} for arm in arm_envs}
    device_seen = None
    case_ord = {c[0]: i for i, c in enumerate(cases)}
    for rep in range(a.reps * 2):
        arm_items = list(arm_envs.items())
        if rep % 2:
            arm_items.reverse()  # true ABBA: alternate arm order per rotation
        for arm, env in arm_items:
            for (name, NLc, L, fmt, swiglu) in cases:
                prov, dev, tj, dig = run_child(
                    a.python,
                    (NLc, L, 1 if fmt == "nvfp4" else 0, 1 if swiglu else 0,
                     a.k, a.n_gu, a.n_dn, a.experts, a.seed + case_ord[name]),
                    env, scripts_dir)
                if a.expected_rev not in prov:
                    sys.exit(f"FAIL CLOSED: wheel {prov} lacks expected rev "
                             f"{a.expected_rev} (arm={arm} case={name})")
                if device_seen is None:
                    device_seen = dev
                    print(f"DEVICE={json.dumps(dev)}", flush=True)
                elif dev.get("device_name") != device_seen.get("device_name"):
                    sys.exit(f"FAIL CLOSED: device changed mid-run: first={device_seen!r} "
                             f"now={dev!r} (arm={arm} case={name})")
                if a.expect_device not in str(dev.get("device_name", "")):
                    sys.exit(f"FAIL CLOSED: device {dev!r} does not match "
                             f"--expect-device {a.expect_device!r}")
                results[arm].setdefault(name, {"digests": [], "times": []})
                results[arm][name]["digests"].append(dig)
                results[arm][name]["times"].append(tj["leg"])

    ref_arm = a.arms.split(",")[0]
    ok = True
    for (name, *_rest) in cases:
        ref = results[ref_arm][name]
        print(f"\n== {name} (ref arm={ref_arm})")
        for arm in a.arms.split(","):
            r = results[arm][name]
            med = median(r["times"])
            if r["digests"] != ref["digests"]:
                if not a.allow_numerics:
                    ok = False
                    print(f"   arm={arm}: DIGEST MISMATCH vs {ref_arm}")
                else:
                    print(f"   arm={arm} (digest differs vs {ref_arm}; timing-only): "
                          f"med {med:.2f} ms  legs {['%.2f' % t for t in sorted(r['times'])]}")
                continue
            print(f"   arm={arm}: med {med:.2f} ms  legs {['%.2f' % t for t in sorted(r['times'])]}")
    if not ok:
        sys.exit("PARITY FAIL across arms (rerun with --allow-numerics for timing-only)")
    print("\nTIMING_ONLY_RUN: arms noted above are NOT bit-identical to the ref arm"
          if any(results[arm_][c[0]]["digests"] != results[a.arms.split(',')[0]][c[0]]["digests"]
                 for arm_ in a.arms.split(",") for c in cases)
          else "\nALL_ARMS_BIT_IDENTICAL")
    return 0


if __name__ == "__main__":
    sys.exit(main())
