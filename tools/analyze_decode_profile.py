#!/usr/bin/env python3
"""Per-token decode profile analyzer.

Inputs:
  --profile  MLX_OMARCHY_GPU_PROFILE NDJSON (events: meta/b/d/s/q/j/end)
  --windows  driver jsonl (meta line + per-token t0/t1)
  --compute-h  overlay/mlx/backend/omarchy/compute.h (kernel enum names)
  --model-bytes  total model weight bytes (optional; reports how much of
    it the measured weight stream covers)

Method:
  - Windows: token i window = [t1[i-1], t1[i]] (steady state: everything
    the host+GPU did to produce token i, from the moment token i-1 was
    delivered). Token 0 uses [meta.start, t1[0]] and is reported separately.
  - d-records carry no host clock, only the submission id "s". Map each
    submission id to a window via its "s" event host time; dispatches
    inherit that window. Submissions whose s-time falls before the first
    window are warmup/prefill and are excluded.
  - Kernel GPU time = (t1-t0) GPU ticks * meta.period_ns. Profiler build
    inserts barriers per dispatch, inflating absolute times ~10-30%; treat
    kernel times as RELATIVE shares, take wall/dispatch/submit/join counts
    as exact.
"""
import argparse
import json
import math
import re
import statistics
import sys


def kernel_names(path):
    with open(path, encoding="utf-8") as source:
        text = re.sub(r"/\*.*?\*/|//[^\n]*", "", source.read(), flags=re.DOTALL)
    enum = re.search(r"\benum\s+class\s+ComputeKernel\b[^{]*\{(.*?)\};", text, re.DOTALL)
    if enum is None:
        raise ValueError(f"missing ComputeKernel enum in {path}")
    names = []
    for entry in enum.group(1).split(","):
        entry = entry.strip()
        if not entry:
            continue
        member = re.fullmatch(r"(\w+)(?:\s*=\s*(\d+))?", entry)
        if member is None:
            raise ValueError(f"unsupported ComputeKernel entry {entry!r} in {path}")
        name, value = member.groups()
        index = int(value) if value is not None else len(names)
        if index != len(names):
            raise ValueError(f"non-sequential ComputeKernel id {index} in {path}")
        names.append(name)
    return names


def is_honeykrisp_device(device_name):
    name = (device_name or "").lower()
    return "apple" in name or "honeykrisp" in name


# Kernels that stream model weights in decode (dense/quant GEMV+GEMM and
# dequant), vs activation-only work. A weight dispatch's largest binding
# is its weight read; the small bindings beside it are activations.
WEIGHT_KERNEL_PREFIXES = ("Matmul", "Qmm", "GatherQmm", "Dequant")


def is_weight_kernel(name):
    return name.startswith(WEIGHT_KERNEL_PREFIXES)


def tick_delta(start, end, valid_bits):
    if end >= start:
        return end - start
    if valid_bits >= 64 or valid_bits == 0:
        return end - start
    m = 1 << valid_bits
    d = (end - start) % m
    return d if d <= (m >> 1) else d - m


ap = argparse.ArgumentParser()
ap.add_argument("--profile", required=True)
ap.add_argument("--windows", required=True)
ap.add_argument("--compute-h", required=True)
ap.add_argument("--out", default="")
ap.add_argument("--timing-mode", choices=("auto", "dt1", "t1-t0"), default="auto",
                help="auto uses dt1=t1[i]-t1[i-1] (same submit) on Apple/Honeykrisp and t1-t0 elsewhere")
ap.add_argument("--model-bytes", type=float, default=0.0,
                help="total model weight bytes; adds coverage vs the per-token weight stream")
a = ap.parse_args()

names = kernel_names(a.compute_h)

def _finite_number(value):
    """True for a number a float ratio can hold. `--model-bytes inf` or a
    `period_ns` of NaN read fine as floats but poison every downstream
    ratio: model_coverage/GB/s come out inf or nan and land in the receipt
    as if measured. A bool is not a number here (True would count as 1),
    and a 400-digit int raises OverflowError inside isfinite - caught now,
    not a traceback."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return False
    try:
        return math.isfinite(value)
    except (TypeError, OverflowError):
        return False


meta = None
wins = []
for line in open(a.windows):
    line = line.strip()
    if not line:
        continue
    try:
        r = json.loads(line)
    except json.JSONDecodeError:
        continue
    if not isinstance(r, dict):
        continue
    if "prompt" in r:
        meta = r
    elif "t1" in r:
        wins.append(r)

if meta is None or "start_monotonic" not in meta:
    raise SystemExit(f"no meta record with start_monotonic in {a.windows}")
start = meta["start_monotonic"]
edges = [start] + [w["t1"] for w in wins]
period_ns = 1.0
valid_bits = 64
device_name = ""

# Pass 1: read all events; keep s/j/b with host times, collect d by sub.
subs = {}          # sub -> {"t": s-event host time, "d": [drec]}
joins = []
begins = []
n_dropped = 0
endrec = None
for line in open(a.profile):
    try:
        r = json.loads(line)
    except json.JSONDecodeError:
        continue
    k = r.get("k")
    if k == "meta":
        period_ns = r["period_ns"]
        valid_bits = r["valid_bits"]
        device_name = r.get("device", "")
    elif k == "s":
        subs.setdefault(r["s"], {"t": r["t"], "d": []})
    elif k == "d":
        subs.setdefault(r["s"], {"t": None, "d": []})["d"].append(r)
    elif k == "j":
        joins.append(r)
    elif k == "b":
        begins.append(r)
    elif k == "end":
        endrec = r

if not _finite_number(period_ns) or period_ns <= 0:
    # gpu_ns = ticks * period_ns: a 0/negative/NaN period zeroes or poisons
    # every kernel time, and the receipt would still print.
    raise SystemExit(f"profile meta period_ns must be a finite number > 0, got {period_ns!r}")
if a.model_bytes < 0 or not _finite_number(a.model_bytes):
    # model_coverage / model_GB_s = model_bytes-scaled bytes over GPU ns:
    # inf/nan emit inf/nan into the receipt, negatives fabricate coverage.
    raise SystemExit(f"--model-bytes must be a finite number >= 0, got {a.model_bytes!r}")

# Assign submissions to token windows by submit host time.
def win_of(t):
    if t is None:
        return -1
    for i in range(len(edges) - 1):
        if edges[i] <= t < edges[i + 1]:
            return i
    return -2  # after last token / before start handled by -1 sentinel order


rows = []
for i in range(len(wins)):
    rows.append({"wall_ns": edges[i + 1] - edges[i], "disp": 0, "sub": 0,
                 "join": 0, "gpu_ns": 0.0, "join_wait_ns": 0,
                 "submit_host_ns": 0, "kern": {}, "kc": {},
                 "w_ns": {}, "w_cnt": {}, "w_bytes": {}})

use_dt1 = (
    a.timing_mode == "dt1"
    or (a.timing_mode == "auto" and is_honeykrisp_device(device_name))
)

unassigned = {"disp": 0, "gpu_ns": 0.0}
for sid, s in subs.items():
    w = win_of(s["t"])
    prev_t1 = None
    # Follow producer emission order within each submit so counter wraps
    # stay ordered and an untimed dispatch breaks the dt1 chain.
    for d in s["d"]:
        t0, t1 = d.get("t0"), d.get("t1")
        has_ticks = t0 is not None and t1 is not None
        if w < 0:
            unassigned["disp"] += 1
            prev_t1 = t1 if has_ticks else None
            continue
        r = rows[w]
        r["disp"] += 1
        gpu = 0.0
        if has_ticks:
            if use_dt1:
                dt = (
                    tick_delta(prev_t1, t1, valid_bits)
                    if prev_t1 is not None
                    else tick_delta(t0, t1, valid_bits)
                )
                if dt >= 0:
                    gpu = dt * period_ns
            elif t1 >= t0:
                gpu = (t1 - t0) * period_ns
            prev_t1 = t1
        else:
            prev_t1 = None
        r["gpu_ns"] += gpu
        e = d.get("e")
        kn = (names[e]
              if isinstance(e, int) and not isinstance(e, bool) and 0 <= e < len(names)
              else f"e{e}")
        key = f"{kn}|n={d['n']}|op={d['op']}"
        r["kern"][key] = r["kern"].get(key, 0.0) + gpu
        r["kc"][key] = r["kc"].get(key, 0) + 1
        if is_weight_kernel(kn):
            r["w_ns"][kn] = r["w_ns"].get(kn, 0.0) + gpu
            r["w_cnt"][kn] = r["w_cnt"].get(kn, 0) + 1
            bindings = d.get("b") or []
            r["w_bytes"][kn] = r["w_bytes"].get(kn, 0) + max(
                (b[2] for b in bindings if isinstance(b, list) and len(b) >= 3),
                default=0,
            )

for j in joins:
    w = win_of(j["t"])
    if w >= 0:
        rows[w]["join"] += 1
        rows[w]["join_wait_ns"] += j.get("wait", 0)

# Count submits per window directly from s events.
for sid, s in subs.items():
    w = win_of(s["t"])
    if w >= 0:
        rows[w]["sub"] += 1
        rows[w]["submit_host_ns"] += s.get("dur", 0)

steady = rows[4:] if len(rows) > 8 else rows[1:]
sumr = lambda k: sum(r[k] for r in steady)
med = lambda k: statistics.median([r[k] for r in steady]) if steady else 0
wall_ms = sumr("wall_ns") / 1e6
gpu_ms = sumr("gpu_ns") / 1e6

# Top kernels aggregated over steady tokens.
agg = {}
aggc = {}
for r in steady:
    for k, v in r["kern"].items():
        agg[k] = agg.get(k, 0.0) + v
    for k, v in r["kc"].items():
        aggc[k] = aggc.get(k, 0) + v

# Weight-streaming kernels: bytes = largest binding range per dispatch
# (the weight tensor beside small activation bindings). GB/s is bound
# weight bytes over that kernel's GPU ns across steady tokens.
w_ns = {}
w_cnt = {}
w_bytes = {}
for r in steady:
    for k, v in r["w_ns"].items():
        w_ns[k] = w_ns.get(k, 0.0) + v
    for k, v in r["w_cnt"].items():
        w_cnt[k] = w_cnt.get(k, 0) + v
    for k, v in r["w_bytes"].items():
        w_bytes[k] = w_bytes.get(k, 0) + v

w_tot_bytes = sum(w_bytes.values())
w_tok_bytes = w_tot_bytes / len(steady) if steady else 0
# R81: GB/s given the model's weight bytes — each kernel's share of the
# model's per-token weight stream over its per-token GPU time. Only
# meaningful with --model-bytes (the bound-byte stream scaled to the true
# weight size).
model_scale = (a.model_bytes / w_tok_bytes) if (a.model_bytes and w_tok_bytes) else 0.0
per_kernel = sorted(
    [(k, w_cnt[k], round(w_ns[k] / 1e6, 3),
      w_bytes[k],
      round(w_bytes[k] / w_ns[k], 1) if w_ns[k] else 0,
      round((w_bytes[k] * model_scale) / w_ns[k], 1)
      if w_ns[k] and model_scale else 0)
     for k in w_ns],
    key=lambda x: -x[4],
)
weight_bandwidth = {
    "model_bytes": a.model_bytes or None,
    "weight_bytes_total": w_tot_bytes,
    "weight_bytes_per_token": round(w_tok_bytes, 1),
    "model_coverage": round(w_tok_bytes / a.model_bytes, 4) if a.model_bytes else None,
    "per_kernel": [
        {"kernel": k, "dispatches": c, "gpu_ms": ms,
         "weight_bytes": wb, "weight_GB_s": g, "model_GB_s": gm}
        for k, c, ms, wb, g, gm in per_kernel
    ],
}

out = {
    "period_ns": period_ns,
    "valid_bits": valid_bits,
    "timing_mode": "dt1" if use_dt1 else "t1-t0",
    "tokens": len(wins),
    "steady_tokens": len(steady),
    "steady": {
        "wall_ms_total": round(wall_ms, 3),
        "wall_ms_median": round(med("wall_ns") / 1e6, 3),
        "tok_s_from_wall": round(1000.0 * (len(steady)) / wall_ms, 2) if wall_ms else 0,
        "gpu_ms_total": round(gpu_ms, 3),
        "gpu_ms_median": round(med("gpu_ns") / 1e6, 3),
        "gpu_busy_fraction": round(gpu_ms / wall_ms, 3) if wall_ms else 0,
        "dispatches_per_token_median": med("disp"),
        "submits_per_token_median": med("sub"),
        "joins_per_token_median": med("join"),
        "join_wait_ms_median": round(med("join_wait_ns") / 1e6, 3),
        "submit_host_ms_median": round(med("submit_host_ns") / 1e6, 3),
    },
    "token0": {"wall_ms": round(rows[0]["wall_ns"] / 1e6, 3),
               "disp": rows[0]["disp"], "sub": rows[0]["sub"]} if rows else None,
    "unassigned_dispatches": unassigned["disp"],
    "end": endrec,
    "top_kernels_by_gpu_ms": sorted(
        [(k, round(v / 1e6, 3), aggc[k]) for k, v in agg.items()], key=lambda x: -x[1]
    )[:20],
    "top_kernels_by_count": sorted(
        [(k, n, round(agg.get(k, 0.0) / 1e6, 3)) for k, n in aggc.items()], key=lambda x: -x[1]
    )[:20],
    "weight_bandwidth": weight_bandwidth,
    "per_token": [
        {"i": i + 4, "wall_ms": round(r["wall_ns"] / 1e6, 3), "gpu_ms": round(r["gpu_ns"] / 1e6, 3),
         "disp": r["disp"], "sub": r["sub"], "join": r["join"]}
        for i, r in enumerate(rows)
    ],
}
js = json.dumps(out, indent=1)
if a.out:
    open(a.out, "w").write(js)
print(js)

if per_kernel:
    mb_tok = w_tok_bytes / 1e6
    sys.stderr.write("\nweight GB/s (bound weight bytes / kernel GPU ns, steady tokens)\n")
    sys.stderr.write(f"{'kernel':<24} {'disp':>6} {'gpu_ms':>10} {'MB/tok':>10} "
                     f"{'GB/s':>8} {'GB/s@model':>10}\n")
    for k, c, ms, wb, g, gm in per_kernel[:20]:
        sys.stderr.write(
            f"{k:<24} {c:>6} {ms:>10.3f} {wb / len(steady) / 1e6:>10.2f} "
            f"{g:>8.1f} {gm:>10.1f}\n")
    sys.stderr.write(f"{'TOTAL':<24} {sum(w_cnt.values()):>6} "
                     f"{sum(w_ns.values()) / 1e6:>10.3f} {mb_tok:>10.2f} "
                     f"{w_tot_bytes / sum(w_ns.values()) if sum(w_ns.values()) else 0:>8.1f} "
                     f"{(a.model_bytes / (sum(w_ns.values()) / len(steady))) if (model_scale and sum(w_ns.values())) else 0:>10.1f}\n")
    if a.model_bytes:
        sys.stderr.write(
            f"model_bytes={a.model_bytes:.0f}  coverage={weight_bandwidth['model_coverage']:.4f}\n")
