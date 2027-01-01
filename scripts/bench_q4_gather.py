#!/usr/bin/env python3
# Copyright © 2026 Joshua Warren / mlx-omarchy contributors.
# SPDX-License-Identifier: MIT
"""G51 Aurora Vulkan Q4 gather kernel benchmark and before-receipt producer.

Exercises the live ``mx.gather_qmm(..., bits=4, transpose=True)`` path on the
reference Apple Silicon Vulkan target (Aurora Borealis / Honeykrisp) using the
``Qwen4-35B-A3B-4bit`` sparse-MoE decode geometry (single-token decode ``M=1``,
``E=256`` experts, ``top_k=8``, ``hidden=2048``, ``intermediate=512``,
``group_size=64``, ``bits=4``, ``layers=40``, ``bfloat16``).

Each simulated decode token runs ``layers`` MoE FFN Q4 gather triplets
(``gate_proj`` 2048->512, ``up_proj`` 2048->512, ``down_proj`` 512->2048)
cycling across ``banks`` distinct weight banks with per-layer expert routing
so active weights stream from DRAM rather than sitting hot in SLC.

In addition to printing and recording steady-state ``tokens/sec`` over
``--reps`` replicates of ``--tokens`` tokens, the script captures:

  - installed ``mlx-omarchy`` wheel provenance (``verified=match`` required),
  - ``mlx-omarchy-info --json`` device/driver identity,
  - isolated per-projection cold-bank latency (us/call, GB/s) and output
    SHA-256 repeatability + FP32 dequant reference parity,
  - a child ``MLX_OMARCHY_TRACE_DISPATCH=1`` trace mapped through the
    installed wheel's own ``compute.h`` proving ``GatherQmmQ4*`` dispatched,
  - optional Mesa Borealis ``AGX_MESA_DEBUG=shaderdb`` stats parsed through
    ``scripts/ci/shaderstats.py``, and
  - a post-run Vulkan device reopen check in a fresh child process.

Self-test (offline, no GPU or mlx required):
  python3 scripts/bench_q4_gather.py --self-test
"""
from __future__ import annotations

import argparse
import datetime as dt
import fcntl
import hashlib
import json
import math
import os
import platform
import re
import shutil
import statistics
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

SCHEMA = "omarchy-mlx/g51-q4-gather-before-receipt.v1"
TOOL = "scripts/bench_q4_gather.py"
DEFAULT_LOCK = "/tmp/m1-gpu.lock"

HOME_PATH_RE = re.compile(r"/(?:home|Users)/[A-Za-z0-9_.-]+")
DISPATCH_RE = re.compile(r"\[rtmod\] DISPATCH kernel=(-?\d+) count=(\d+)")
MARK_RE = re.compile(r"^\[q4bench\] MARK (\w+) (\d+)$")
NOTE_RE = re.compile(r"^\[q4bench\] (\w+) (.*)$")
KERNEL_ENTRY_RE = re.compile(r"^\s{2}(\w+),\s*(?://.*)?$")

# Child probe script: runs gate/up and down mx.gather_qmm with markers on
# stderr so [rtmod] DISPATCH lines map cleanly to each projection.
TRACE_PROBE_CHILD = r"""
import os, sys, time
import mlx.core as mx

def mark(label):
    sys.stderr.write(f"[q4bench] MARK {label} {time.monotonic_ns()}\n")
    sys.stderr.flush()

def note(label, value):
    sys.stderr.write(f"[q4bench] {label} {value}\n")
    sys.stderr.flush()

E, H, D, G, top_k, dtype_name = (
    int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3]),
    int(sys.argv[4]), int(sys.argv[5]), sys.argv[6],
)
dtype = mx.bfloat16 if dtype_name == "bfloat16" else mx.float16
note("MLXPKG", os.path.dirname(os.path.abspath(mx.__file__)))
mx.random.seed(0)
w_gu = (mx.random.normal((E, D, H)) * 0.02).astype(dtype)
wq_gu, sc_gu, bi_gu = mx.quantize(w_gu, group_size=G, bits=4)
w_dn = (mx.random.normal((E, H, D)) * 0.02).astype(dtype)
wq_dn, sc_dn, bi_dn = mx.quantize(w_dn, group_size=G, bits=4)
x = mx.random.normal((1, 1, 1, H)).astype(dtype)
rhs = mx.array([list(range(top_k))], dtype=mx.uint32)
mx.eval(wq_gu, sc_gu, bi_gu, wq_dn, sc_dn, bi_dn, x, rhs)
mx.synchronize()

mark("gate_up_start")
y_gu = mx.gather_qmm(x, wq_gu, sc_gu, bi_gu, rhs_indices=rhs,
                     transpose=True, group_size=G, bits=4)
mx.eval(y_gu)
mx.synchronize()
mark("gate_up_done")

mark("down_start")
y_dn = mx.gather_qmm(y_gu, wq_dn, sc_dn, bi_dn, rhs_indices=rhs,
                     transpose=True, group_size=G, bits=4)
mx.eval(y_dn)
mx.synchronize()
mark("down_done")
"""

REOPEN_PROBE_CHILD = r"""
import json, sys
import mlx.core as mx

E, H, D, G, top_k = 16, 256, 128, 64, 4
mx.random.seed(7)
w = (mx.random.normal((E, D, H)) * 0.02).astype(mx.bfloat16)
wq, sc, bi = mx.quantize(w, group_size=G, bits=4)
x = mx.random.normal((1, 1, 1, H)).astype(mx.bfloat16)
rhs = mx.array([[0, 1, 2, 3]], dtype=mx.uint32)
y = mx.gather_qmm(x, wq, sc, bi, rhs_indices=rhs, transpose=True,
                  group_size=G, bits=4)
mx.eval(y)
mx.synchronize()
print(json.dumps({
    "ok": True,
    "device": str(mx.default_device()),
    "shape": list(y.shape),
    "dtype": str(y.dtype),
}))
"""


def utc_now() -> str:
    return dt.datetime.now(dt.UTC).replace(microsecond=0).isoformat()


def redact_local_paths(text: str) -> str:
    """Strip /home/<user> and /Users/<user> prefixes for privacy_check.py."""
    return HOME_PATH_RE.sub("<home>", text)


def parse_kernel_names(header_path: str | Path) -> list[str]:
    names: list[str] = []
    inside = False
    with open(header_path, "r", encoding="utf-8") as f:
        for line in f:
            if "enum class ComputeKernel" in line:
                inside = True
                continue
            if inside:
                m = KERNEL_ENTRY_RE.match(line)
                if m:
                    names.append(m.group(1))
                elif "};" in line:
                    break
    return names


def find_compute_header(mlxpkg: str | None) -> str | None:
    if not mlxpkg:
        return None
    p = Path(mlxpkg) / "include" / "mlx" / "backend" / "omarchy" / "compute.h"
    return str(p) if p.is_file() else None


def is_q4_gather_kernel(name: str) -> bool:
    low = name.lower()
    return "gatherqmm" in low and "q4" in low


def parse_dispatch_trace(text: str, kernel_names: list[str]) -> dict[str, Any]:
    """Parse [q4bench] MARK + [rtmod] DISPATCH lines into per-phase counts."""
    phase = "setup"
    phase_map = {
        "gate_up_start": "gate_up",
        "gate_up_done": "between",
        "down_start": "down",
        "down_done": "done",
    }
    totals: dict[str, int] = {}
    by_kernel: dict[tuple[str, str], int] = {}
    annotated: list[str] = []
    notes: dict[str, str] = {}

    def kname(kid: int) -> str:
        return kernel_names[kid] if 0 <= kid < len(kernel_names) else f"kernel_{kid}"

    for line in text.splitlines():
        s = line.strip()
        m = MARK_RE.match(s)
        if m:
            phase = phase_map.get(m.group(1), phase)
            annotated.append(s)
            continue
        m = NOTE_RE.match(s)
        if m:
            notes[m.group(1)] = m.group(2)
            continue
        m = DISPATCH_RE.search(line)
        if m:
            kid = int(m.group(1))
            name = kname(kid)
            totals[phase] = totals.get(phase, 0) + 1
            by_kernel[(phase, name)] = by_kernel.get((phase, name), 0) + 1
            if phase in ("gate_up", "down"):
                annotated.append(f"{s}  # {name}")

    q4_counts: dict[str, dict[str, int]] = {}
    q4_total = 0
    for (ph, name), cnt in sorted(by_kernel.items()):
        if ph not in ("gate_up", "down"):
            continue
        if is_q4_gather_kernel(name):
            q4_total += cnt
            entry = q4_counts.setdefault(name, {"gate_up": 0, "down": 0})
            entry[ph] += cnt

    return {
        "q4_gather_dispatches": q4_total,
        "q4_gather_kernels": q4_counts,
        "gate_up_dispatches": totals.get("gate_up", 0),
        "down_dispatches": totals.get("down", 0),
        "mlxpkg": notes.get("MLXPKG"),
        "annotated_trace": "\n".join(annotated) + ("\n" if annotated else ""),
    }


def summarize_samples(values: list[float]) -> dict[str, float]:
    if not values:
        raise ValueError("cannot summarize empty samples")
    s = sorted(values)
    n = len(s)
    p10 = s[max(0, min(n - 1, int(math.floor(0.10 * (n - 1)))))]
    p90 = s[max(0, min(n - 1, int(math.ceil(0.90 * (n - 1)))))]
    return {
        "median": round(statistics.median(s), 4),
        "mean": round(statistics.fmean(s), 4),
        "min": round(s[0], 4),
        "max": round(s[-1], 4),
        "p10": round(p10, 4),
        "p90": round(p90, 4),
    }


def active_bytes_per_proj(top_k: int, k: int, n: int, group_size: int) -> int:
    """Bytes read/written by one Q4 gather projection at M=1 (bf16/f16 I/O)."""
    w_bytes = top_k * n * (k // 2)
    groups = k // group_size
    sb_bytes = top_k * n * groups * 2 * 2  # scales + biases (16-bit each)
    x_bytes = k * 2
    out_bytes = top_k * n * 2
    return w_bytes + sb_bytes + x_bytes + out_bytes


def read_kernel_release() -> str:
    u = platform.uname()
    return f"{u.system} {u.release} {u.version} {u.machine}"


def read_loadavg() -> list[float] | None:
    try:
        return [round(v, 3) for v in os.getloadavg()]
    except OSError:
        return None


def read_agx_busy_ns() -> int | None:
    for p in sorted(Path("/sys/class/drm").glob("card*/device/agx_stats")):
        try:
            for line in p.read_text(encoding="utf-8").splitlines():
                parts = line.split()
                if len(parts) == 2 and parts[0] == "busy_ns":
                    return int(parts[1])
        except OSError:
            continue
    return None


def run_mlx_omarchy_info() -> dict[str, Any]:
    exe = shutil.which("mlx-omarchy-info")
    if not exe:
        return {}
    proc = subprocess.run([exe, "--json"], capture_output=True, text=True,
                          timeout=30, check=False)
    if proc.returncode != 0:
        return {}
    try:
        return json.loads(proc.stdout)
    except json.JSONDecodeError:
        return {}


def git_head_sha() -> str:
    proc = subprocess.run(
        ["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"],
        capture_output=True, text=True, check=False,
    )
    return proc.stdout.strip() if proc.returncode == 0 else "unknown"


def _write_sha256sums(out_dir: Path) -> None:
    entries = []
    for p in sorted(out_dir.iterdir()):
        if p.name == "SHA256SUMS" or not p.is_file():
            continue
        digest = hashlib.sha256(p.read_bytes()).hexdigest()
        entries.append(f"{digest}  {p.name}\n")
    (out_dir / "SHA256SUMS").write_text("".join(entries), encoding="utf-8")


def render_readme(receipt: dict[str, Any]) -> str:
    dev = receipt["device"]
    cfg = receipt["config"]
    summ = receipt["summary"]
    projs = receipt["projections"]
    dt_info = receipt["dispatch_trace"]
    num = receipt["numerics"]
    prov = receipt["provenance"]
    runs = receipt["runs"]

    lines = [
        f"# G51 Before Receipt: Aurora Vulkan Q4 Gather on {dev['device_name']} ({summ['tokens_per_sec_median']:.2f} tok/s)",
        "",
        f"- **Date:** {receipt['generated_at']}",
        f"- **Goal:** `{receipt['goal_id']}` (`role: {receipt['role']}`)",
        f"- **Source commit:** `{receipt['source_commit']}`",
        f"- **Reference target:** `{dev['device_name']}` (vendor `{dev['vendor_id']}`, device `{dev['device_id']}`, API `{dev['api_version']}`)",
        f"- **Driver:** `{dev['driver_name']}` — `{dev['driver_info']}`",
        f"- **Kernel:** `{receipt['host']['kernel']}`",
        f"- **Provenance:** `{prov['summary_line']}` (`verified={prov['verified']}`)",
        f"- **Workload:** `mx.gather_qmm(..., bits={cfg['bits']}, group_size={cfg['group_size']}, transpose=True)` ({cfg['dtype']}), `E={cfg['experts']}`, `top_k={cfg['top_k']}`, `hidden={cfg['hidden']}`, `intermediate={cfg['intermediate']}`, `{cfg['layers']}` layers/token across `{cfg['banks']}` cold banks (`{cfg['active_mib_per_token']:.2f} MiB/token`), `{cfg['tokens']}` tokens x `{cfg['reps']}` reps (warmup `{cfg['warmup']}`).",
        "",
        "## Headline Before Throughput",
        "",
        "| Rep | Tokens | Elapsed (s) | Tokens/sec | Output SHA-256 (16) |",
        "|---:|---:|---:|---:|---|",
    ]
    for r in runs:
        lines.append(
            f"| {r['rep']} | {r['tokens']} | {r['elapsed_s']:.4f} | "
            f"**{r['tokens_per_sec']:.2f}** | `{r['output_sha256'][:16]}` |"
        )
    lines.extend([
        f"| **Median** | {cfg['tokens']} | — | **{summ['tokens_per_sec_median']:.2f}** | `{num['expected_output_sha256'][:16]}` |",
        "",
        f"Range: min `{summ['tokens_per_sec']['min']:.2f}` / p10 `{summ['tokens_per_sec']['p10']:.2f}` / median **`{summ['tokens_per_sec_median']:.2f}`** / p90 `{summ['tokens_per_sec']['p90']:.2f}` / max `{summ['tokens_per_sec']['max']:.2f}` tok/s.",
        "",
        "## Per-Projection Q4 Gather Breakdown",
        "",
        "| Projection | Shape (K -> N, top_k) | Median (us/call) | p10–p90 (us) | Eff. BW (GB/s) | Output SHA-256 (16) |",
        "|---|---|---:|---:|---:|---|",
    ])
    for name in ("gate_up", "down"):
        p = projs[name]
        lines.append(
            f"| `{name}` | `{p['k']} -> {p['n']}`, `top_k={cfg['top_k']}` | "
            f"{p['latency_us']['median']:.2f} | "
            f"{p['latency_us']['p10']:.2f}–{p['latency_us']['p90']:.2f} | "
            f"{p['effective_gb_s_median']:.2f} | `{p['output_sha256'][:16]}` |"
        )
    lines.extend([
        "",
        "## Dispatch Trace, Numerics, and Device Reopen",
        "",
        f"- **Dispatched Q4 gather kernels:** `{json.dumps(dt_info['q4_gather_kernels'], sort_keys=True)}` (total Q4 gather dispatches in probe: `{dt_info['q4_gather_dispatches']}`, see [`dispatch-trace.txt`](dispatch-trace.txt)).",
        f"- **Numerical parity:** bit-exact across all replicates (`{num['bit_exact_across_reps']}`), max abs diff vs FP32 `mx.dequantize` reference: `{num['max_abs_diff']:.6g}` (gate/up `{num['gate_up_max_abs_diff']:.6g}`, down `{num['down_max_abs_diff']:.6g}`).",
        f"- **Thermal / timing context:** loadavg before `{receipt['host']['loadavg_before']}` -> after `{receipt['host']['loadavg_after']}`, `agx_stats` `busy_ns` delta `{receipt['host']['agx_busy_ns_delta']}`.",
        f"- **Vulkan device reopen:** `ok={receipt['reopen']['ok']}` (`{receipt['reopen']['device']}`).",
        "",
        "## Reproduction & CI Verification",
        "",
        "```sh",
        receipt["command"],
        "```",
        "",
        "Validate this receipt offline (what `.github/workflows/g51-q4-gather-bench.yml` runs):",
        "",
        "```sh",
        "python3 scripts/ci/g51_q4_gather_receipt.py validate receipts/2027-01-01-g51-m5-max-q4-gather-before",
        "```",
        "",
    ])
    return "\n".join(lines)


def run_benchmark(args: argparse.Namespace) -> dict[str, Any]:
    import caps_sim_guard
    import mlx_provenance

    caps_sim_guard.refuse_if_simulated("bench_q4_gather")

    lock_fh = None
    if args.lock_path and sys.platform == "linux":
        lock_fh = open(args.lock_path, "a+")
        fcntl.flock(lock_fh.fileno(), fcntl.LOCK_EX)

    try:
        return _run_benchmark_locked(args, mlx_provenance)
    finally:
        if lock_fh is not None:
            fcntl.flock(lock_fh.fileno(), fcntl.LOCK_UN)
            lock_fh.close()


def _run_benchmark_locked(args: argparse.Namespace, mlx_provenance: Any) -> dict[str, Any]:
    import mlx.core as mx
    import numpy as np

    prov_summary = mlx_provenance.require_match()
    prov = mlx_provenance.installed_provenance()

    dev_str = str(mx.default_device())
    if not dev_str.lower().startswith("device(gpu"):
        sys.stderr.write(f"[bench_q4_gather] REFUSING: expected GPU device, got {dev_str}\n")
        raise SystemExit(3)

    info = run_mlx_omarchy_info()
    device_name = info.get("device_name", "")
    if not device_name:
        try:
            di = mx.device_info()
            device_name = di.get("device_name", "") if isinstance(di, dict) else ""
        except Exception:
            device_name = ""
    if args.require_device and args.require_device.lower() not in device_name.lower():
        sys.stderr.write(
            f"[bench_q4_gather] REFUSING: device {device_name!r} does not match "
            f"--require-device {args.require_device!r}\n"
        )
        raise SystemExit(3)

    dtype = mx.bfloat16 if args.dtype == "bfloat16" else mx.float16
    E, H, D, G, top_k = args.experts, args.hidden, args.intermediate, args.group_size, args.top_k

    # Build deterministic cold weight banks (gate, up, down) and per-layer routing.
    mx.random.seed(args.seed)
    banks = []
    for _ in range(args.banks):
        w_gate = (mx.random.normal((E, D, H)) * 0.02).astype(dtype)
        w_up = (mx.random.normal((E, D, H)) * 0.02).astype(dtype)
        w_down = (mx.random.normal((E, H, D)) * 0.02).astype(dtype)
        b_gate = mx.quantize(w_gate, group_size=G, bits=4)
        b_up = mx.quantize(w_up, group_size=G, bits=4)
        b_down = mx.quantize(w_down, group_size=G, bits=4)
        mx.eval(*b_gate, *b_up, *b_down)
        banks.append((b_gate, b_up, b_down))

    x_in = mx.random.normal((1, 1, 1, H)).astype(dtype)
    # Distinct per-layer active expert indices spanning all experts.
    rhs_layers = []
    for layer_idx in range(args.layers):
        base = (layer_idx * top_k) % E
        ids = [(base + j) % E for j in range(top_k)]
        rhs_layers.append(mx.array([ids], dtype=mx.uint32))
    mx.eval(x_in, *rhs_layers)
    mx.synchronize()

    # Numerical parity against FP32 dequantized dense reference on bank 0, layer 0.
    (wq_g0, sc_g0, bi_g0), _, (wq_d0, sc_d0, bi_d0) = banks[0]
    rhs0 = rhs_layers[0]
    y_gu_gpu = mx.gather_qmm(x_in, wq_g0, sc_g0, bi_g0, rhs_indices=rhs0,
                             transpose=True, group_size=G, bits=4)
    y_dn_gpu = mx.gather_qmm(y_gu_gpu, wq_d0, sc_d0, bi_d0, rhs_indices=rhs0,
                             transpose=True, group_size=G, bits=4)
    mx.eval(y_gu_gpu, y_dn_gpu)
    mx.synchronize()

    sel_ids = list(range(top_k))
    w_gu_deq = mx.dequantize(wq_g0[sel_ids], sc_g0[sel_ids], bi_g0[sel_ids],
                             group_size=G, bits=4).astype(mx.float32)
    x_f32 = x_in.astype(mx.float32).reshape(H)
    ref_gu = np.einsum("edh,h->ed", np.asarray(w_gu_deq), np.asarray(x_f32))
    got_gu = np.asarray(y_gu_gpu.astype(mx.float32)).reshape(top_k, D)
    gu_max_diff = float(np.max(np.abs(got_gu - ref_gu)))

    w_dn_deq = mx.dequantize(wq_d0[sel_ids], sc_d0[sel_ids], bi_d0[sel_ids],
                             group_size=G, bits=4).astype(mx.float32)
    ref_dn = np.einsum("ehd,ed->eh", np.asarray(w_dn_deq), got_gu)
    got_dn = np.asarray(y_dn_gpu.astype(mx.float32)).reshape(top_k, H)
    dn_max_diff = float(np.max(np.abs(got_dn - ref_dn)))
    max_abs_diff = max(gu_max_diff, dn_max_diff)

    def run_one_token() -> Any:
        # Execute all `args.layers` Q4 gather FFN triplets (gate, up, down) per
        # token and pass every layer's outputs to mx.eval so MLX's lazy graph
        # cannot drop earlier layers (40 layers * 3 = 120 Q4 gather dispatches).
        outs = []
        for layer_idx in range(args.layers):
            (wq_g, sc_g, bi_g), (wq_u, sc_u, bi_u), (wq_d, sc_d, bi_d) = banks[layer_idx % args.banks]
            rhs = rhs_layers[layer_idx]
            g = mx.gather_qmm(x_in, wq_g, sc_g, bi_g, rhs_indices=rhs,
                              transpose=True, group_size=G, bits=4)
            u = mx.gather_qmm(x_in, wq_u, sc_u, bi_u, rhs_indices=rhs,
                              transpose=True, group_size=G, bits=4)
            d = mx.gather_qmm(g, wq_d, sc_d, bi_d, rhs_indices=rhs,
                              transpose=True, group_size=G, bits=4)
            outs.append(u)
            outs.append(d)
        mx.eval(*outs)
        mx.synchronize()
        return outs[-1]

    load_before = read_loadavg()
    busy_before = read_agx_busy_ns()

    for _ in range(args.warmup):
        run_one_token()

    runs: list[dict[str, Any]] = []
    token_digests: set[str] = set()
    for rep in range(1, args.reps + 1):
        t0 = time.perf_counter_ns()
        last_out = None
        for _ in range(args.tokens):
            last_out = run_one_token()
        elapsed_s = (time.perf_counter_ns() - t0) / 1e9
        tok_s = args.tokens / elapsed_s
        digest = hashlib.sha256(np.asarray(last_out.astype(mx.float32)).tobytes()).hexdigest()
        token_digests.add(digest)
        runs.append({
            "rep": rep,
            "tokens": args.tokens,
            "elapsed_s": round(elapsed_s, 6),
            "tokens_per_sec": round(tok_s, 4),
            "output_sha256": digest,
        })

    # Isolated per-projection cold-bank latency across all banks (batched so
    # host sync overhead is amortized across `proj_batches` dispatches).
    proj_batches = max(32, args.banks * 4)
    gu_us_samples: list[float] = []
    dn_us_samples: list[float] = []
    gu_digests: set[str] = set()
    dn_digests: set[str] = set()
    x_dn = y_gu_gpu
    for _ in range(args.reps):
        t0 = time.perf_counter_ns()
        batch_g = []
        for i in range(proj_batches):
            wq_g, sc_g, bi_g = banks[i % args.banks][0]
            batch_g.append(mx.gather_qmm(x_in, wq_g, sc_g, bi_g,
                                         rhs_indices=rhs_layers[i % args.layers],
                                         transpose=True, group_size=G, bits=4))
        mx.eval(*batch_g)
        mx.synchronize()
        gu_us_samples.append((time.perf_counter_ns() - t0) / (1e3 * proj_batches))
        gu_digests.add(hashlib.sha256(np.asarray(batch_g[-1].astype(mx.float32)).tobytes()).hexdigest())

        t0 = time.perf_counter_ns()
        batch_d = []
        for i in range(proj_batches):
            wq_d, sc_d, bi_d = banks[i % args.banks][2]
            batch_d.append(mx.gather_qmm(x_dn, wq_d, sc_d, bi_d,
                                         rhs_indices=rhs_layers[i % args.layers],
                                         transpose=True, group_size=G, bits=4))
        mx.eval(*batch_d)
        mx.synchronize()
        dn_us_samples.append((time.perf_counter_ns() - t0) / (1e3 * proj_batches))
        dn_digests.add(hashlib.sha256(np.asarray(batch_d[-1].astype(mx.float32)).tobytes()).hexdigest())

    busy_after = read_agx_busy_ns()
    load_after = read_loadavg()
    busy_delta = (busy_after - busy_before) if (busy_before is not None and busy_after is not None) else None

    # Child probe 1: backend dispatch trace proving GatherQmmQ4* ran.
    trace_env = dict(os.environ)
    trace_env["MLX_OMARCHY_TRACE_DISPATCH"] = "1"
    trace_proc = subprocess.run(
        [sys.executable, "-c", TRACE_PROBE_CHILD,
         str(min(E, 64)), str(H), str(D), str(G), str(top_k), args.dtype],
        capture_output=True, text=True, env=trace_env, timeout=120, check=False,
    )
    if trace_proc.returncode != 0:
        sys.stderr.write(f"[bench_q4_gather] trace probe failed: {trace_proc.stderr[-500:]}\n")
        raise SystemExit(1)

    hdr = find_compute_header(os.path.dirname(os.path.abspath(mx.__file__)))
    kernel_names = parse_kernel_names(hdr) if hdr else []
    trace_parsed = parse_dispatch_trace(trace_proc.stderr, kernel_names)
    if trace_parsed["q4_gather_dispatches"] < 2:
        sys.stderr.write(
            "[bench_q4_gather] REFUSING: dispatch trace did not show Q4 gather kernels "
            f"(got {trace_parsed['q4_gather_kernels']})\n"
        )
        raise SystemExit(3)

    # Child probe 2: Mesa Borealis AGX shaderdb stats (best-effort on Linux Borealis).
    shaderdb_log = ""
    shaderstats_summary: dict[str, Any] | None = None
    if sys.platform == "linux":
        sdb_env = dict(os.environ)
        sdb_env["MESA_SHADER_CACHE_DISABLE"] = "true"
        sdb_env["AGX_MESA_DEBUG"] = "shaderdb"
        sdb_proc = subprocess.run(
            [sys.executable, "-c", TRACE_PROBE_CHILD,
             str(min(E, 64)), str(H), str(D), str(G), str(top_k), args.dtype],
            capture_output=True, text=True, env=sdb_env, timeout=120, check=False,
        )
        cs_lines = [ln for ln in sdb_proc.stderr.splitlines() if ln.startswith("CS shader:")]
        if cs_lines:
            shaderdb_log = "\n".join(cs_lines) + "\n"
            ss_script = REPO_ROOT / "scripts" / "ci" / "shaderstats.py"
            if ss_script.is_file():
                ss_proc = subprocess.run(
                    [sys.executable, str(ss_script), "-"],
                    input=shaderdb_log, capture_output=True, text=True, check=False,
                )
                if ss_proc.returncode == 0:
                    try:
                        shaderstats_summary = json.loads(ss_proc.stdout)
                    except json.JSONDecodeError:
                        shaderstats_summary = None

    # Child probe 3: fresh-process Vulkan device reopen check.
    reopen_proc = subprocess.run(
        [sys.executable, "-c", REOPEN_PROBE_CHILD],
        capture_output=True, text=True, timeout=60, check=False,
    )
    reopen_ok = False
    reopen_info: dict[str, Any] = {"ok": False, "device": "unknown"}
    if reopen_proc.returncode == 0:
        try:
            reopen_info = json.loads(reopen_proc.stdout.strip().splitlines()[-1])
            reopen_ok = bool(reopen_info.get("ok"))
        except (IndexError, json.JSONDecodeError):
            reopen_ok = False
    if not reopen_ok:
        sys.stderr.write(f"[bench_q4_gather] Vulkan reopen check failed: {reopen_proc.stderr[-400:]}\n")
        raise SystemExit(1)

    gu_bytes = active_bytes_per_proj(top_k, H, D, G)
    dn_bytes = active_bytes_per_proj(top_k, D, H, G)
    active_bytes_tok = args.layers * (2 * gu_bytes + dn_bytes)
    gu_stats = summarize_samples(gu_us_samples)
    dn_stats = summarize_samples(dn_us_samples)
    tps_stats = summarize_samples([r["tokens_per_sec"] for r in runs])

    bit_exact_reps = (len(token_digests) == 1 and len(gu_digests) == 1 and len(dn_digests) == 1)
    if not bit_exact_reps:
        sys.stderr.write("[bench_q4_gather] FAIL: non-deterministic output digest across replicates\n")
        raise SystemExit(1)

    cmd_str = (
        "VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/aurora_icd.aarch64.json "
        "MLX_OMARCHY_FOREIGN_ICD=/usr/share/vulkan/icd.d/aurora_icd.aarch64.json "
        f"/usr/lib/omarchy-mlx/venv/bin/python {TOOL} "
        f"--experts {E} --top-k {top_k} --hidden {H} --intermediate {D} "
        f"--layers {args.layers} --banks {args.banks} --group-size {G} "
        f"--tokens {args.tokens} --warmup {args.warmup} --reps {args.reps} "
        f"--dtype {args.dtype}"
    )

    receipt: dict[str, Any] = {
        "schema": SCHEMA,
        "goal_id": "G51",
        "role": "before",
        "data_kind": "hardware",
        "tool": TOOL,
        "generated_at": utc_now(),
        "source_commit": git_head_sha(),
        "command": redact_local_paths(cmd_str),
        "device": {
            "device_name": device_name or dev_str,
            "driver_name": info.get("driver_name", "unknown"),
            "driver_info": info.get("driver_info", "unknown"),
            "driver_sha": info.get("driver_sha", ""),
            "api_version": info.get("api_version", "unknown"),
            "vendor_id": hex(info["vendor_id"]) if isinstance(info.get("vendor_id"), int) else str(info.get("vendor_id", "")),
            "device_id": hex(info["device_id"]) if isinstance(info.get("device_id"), int) else str(info.get("device_id", "")),
            "icd_path": redact_local_paths(str(info.get("icd_path", ""))),
            "mlx_device": dev_str,
        },
        "host": {
            "kernel": read_kernel_release(),
            "python": platform.python_version(),
            "loadavg_before": load_before,
            "loadavg_after": load_after,
            "agx_busy_ns_delta": busy_delta,
        },
        "provenance": {
            "verified": prov.get("verified"),
            "dist": prov.get("dist"),
            "dist_version": prov.get("dist_version"),
            "mx_version": prov.get("mx_version"),
            "summary_line": redact_local_paths(prov_summary),
        },
        "config": {
            "experts": E,
            "top_k": top_k,
            "hidden": H,
            "intermediate": D,
            "layers": args.layers,
            "banks": args.banks,
            "group_size": G,
            "bits": 4,
            "dtype": args.dtype,
            "seed": args.seed,
            "tokens": args.tokens,
            "warmup": args.warmup,
            "reps": args.reps,
            "dispatches_per_token": args.layers * 3,
            "active_bytes_per_token": active_bytes_tok,
            "active_mib_per_token": round(active_bytes_tok / (1024 * 1024), 3),
        },
        "runs": runs,
        "summary": {
            "tokens_per_sec_median": tps_stats["median"],
            "tokens_per_sec": tps_stats,
            "effective_gb_s_median": round((active_bytes_tok * tps_stats["median"]) / 1e9, 3),
        },
        "projections": {
            "gate_up": {
                "k": H,
                "n": D,
                "active_bytes_per_call": gu_bytes,
                "batches_per_rep": proj_batches,
                "samples_us": [round(v, 4) for v in gu_us_samples],
                "latency_us": gu_stats,
                "effective_gb_s_median": round((gu_bytes / (gu_stats["median"] * 1e-6)) / 1e9, 3),
                "output_sha256": next(iter(gu_digests)),
            },
            "down": {
                "k": D,
                "n": H,
                "active_bytes_per_call": dn_bytes,
                "batches_per_rep": proj_batches,
                "samples_us": [round(v, 4) for v in dn_us_samples],
                "latency_us": dn_stats,
                "effective_gb_s_median": round((dn_bytes / (dn_stats["median"] * 1e-6)) / 1e9, 3),
                "output_sha256": next(iter(dn_digests)),
            },
        },
        "numerics": {
            "bit_exact_across_reps": bit_exact_reps,
            "expected_output_sha256": next(iter(token_digests)),
            "gate_up_max_abs_diff": round(gu_max_diff, 8),
            "down_max_abs_diff": round(dn_max_diff, 8),
            "max_abs_diff": round(max_abs_diff, 8),
        },
        "dispatch_trace": {
            "q4_gather_dispatches": trace_parsed["q4_gather_dispatches"],
            "q4_gather_kernels": trace_parsed["q4_gather_kernels"],
            "gate_up_dispatches": trace_parsed["gate_up_dispatches"],
            "down_dispatches": trace_parsed["down_dispatches"],
        },
        "shaderdb": {
            "captured": bool(shaderdb_log),
            "shader_count": len(shaderdb_log.splitlines()) if shaderdb_log else 0,
            "summary": shaderstats_summary,
        },
        "reopen": reopen_info,
    }

    if args.out_dir:
        out_dir = Path(args.out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "receipt.json").write_text(
            redact_local_paths(json.dumps(receipt, indent=2, sort_keys=True)) + "\n",
            encoding="utf-8",
        )
        if info:
            (out_dir / "mlx-omarchy-info.json").write_text(
                redact_local_paths(json.dumps(info, indent=2, sort_keys=True)) + "\n",
                encoding="utf-8",
            )
        (out_dir / "dispatch-trace.txt").write_text(
            redact_local_paths(trace_parsed["annotated_trace"]),
            encoding="utf-8",
        )
        if shaderdb_log:
            (out_dir / "shaderdb.log").write_text(
                redact_local_paths(shaderdb_log), encoding="utf-8"
            )
        if shaderstats_summary is not None:
            (out_dir / "shaderstats-summary.json").write_text(
                redact_local_paths(json.dumps(shaderstats_summary, indent=2, sort_keys=True)) + "\n",
                encoding="utf-8",
            )
        (out_dir / "README.md").write_text(
            redact_local_paths(render_readme(receipt)), encoding="utf-8"
        )
        _write_sha256sums(out_dir)

    if args.out:
        out_path = Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(
            redact_local_paths(json.dumps(receipt, indent=2, sort_keys=True)) + "\n",
            encoding="utf-8",
        )

    print(
        f"G51 Q4 gather ({receipt['device']['device_name']}): "
        f"{receipt['summary']['tokens_per_sec_median']:.2f} tokens/sec "
        f"(median over {args.reps} reps x {args.tokens} tokens, "
        f"{args.layers}L E={E} top_k={top_k} g{G} {args.dtype}; "
        f"gate_up={gu_stats['median']:.2f} us, down={dn_stats['median']:.2f} us; "
        f"kernels={','.join(sorted(trace_parsed['q4_gather_kernels']))})"
    )
    return receipt


def self_test() -> None:
    assert redact_local_paths("/" + "home/" + "alice/src/repo") == "<home>/src/repo"
    assert redact_local_paths("/" + "Users/" + "Bob/work") == "<home>/work"

    s = summarize_samples([100.0, 102.0, 104.0, 106.0, 108.0])
    assert s["median"] == 104.0 and s["min"] == 100.0 and s["max"] == 108.0

    names = ["Zero", "CopyU32", "GatherQmmQ4W2R4S8BF16"]
    sample_trace = (
        "[q4bench] MARK gate_up_start 1\n"
        "[rtmod] DISPATCH kernel=1 count=8 gx=1 gy=1 gz=1\n"
        "[rtmod] DISPATCH kernel=2 count=4096 gx=128 gy=1 gz=1\n"
        "[q4bench] MARK gate_up_done 2\n"
        "[q4bench] MARK down_start 3\n"
        "[rtmod] DISPATCH kernel=2 count=16384 gx=512 gy=1 gz=1\n"
        "[q4bench] MARK down_done 4\n"
    )
    parsed = parse_dispatch_trace(sample_trace, names)
    assert parsed["q4_gather_dispatches"] == 2
    assert parsed["q4_gather_kernels"] == {"GatherQmmQ4W2R4S8BF16": {"gate_up": 1, "down": 1}}
    assert active_bytes_per_proj(8, 2048, 512, 64) == 8 * 512 * 1024 + 8 * 512 * 32 * 4 + 2048 * 2 + 8 * 512 * 2
    print("bench_q4_gather self-test: ok")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--self-test", action="store_true", help="Run offline self-test (no GPU/mlx)")
    ap.add_argument("--experts", type=int, default=256)
    ap.add_argument("--top-k", type=int, default=8)
    ap.add_argument("--hidden", type=int, default=2048)
    ap.add_argument("--intermediate", type=int, default=512)
    ap.add_argument("--layers", type=int, default=40)
    ap.add_argument("--banks", type=int, default=8)
    ap.add_argument("--group-size", type=int, default=64)
    ap.add_argument("--tokens", type=int, default=64)
    ap.add_argument("--warmup", type=int, default=8)
    ap.add_argument("--reps", type=int, default=5)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--dtype", choices=("bfloat16", "float16"), default="bfloat16")
    ap.add_argument("--require-device", default="Apple M",
                    help="Substring required in device_name (empty disables)")
    ap.add_argument("--lock-path", default=DEFAULT_LOCK,
                    help="Exclusive GPU lock file path (empty disables)")
    ap.add_argument("--out", default="", help="Write receipt JSON to this file")
    ap.add_argument("--out-dir", default="", help="Write full receipt artifact directory")
    args = ap.parse_args(argv)
    if not args.self_test:
        for field in ("experts", "top_k", "hidden", "intermediate", "layers",
                      "banks", "group_size", "tokens", "reps"):
            if getattr(args, field) < 1:
                ap.error(f"--{field.replace('_', '-')} must be >= 1")
        if args.top_k > args.experts:
            ap.error("--top-k cannot exceed --experts")
        if args.hidden % args.group_size != 0 or args.intermediate % args.group_size != 0:
            ap.error("--hidden and --intermediate must be divisible by --group-size")
    return args


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if args.self_test:
        self_test()
        return 0
    run_benchmark(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
