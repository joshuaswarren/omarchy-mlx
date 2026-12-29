#!/usr/bin/env python3
"""MLX/NAX decode + prefill benchmark harness for the Apple M5 Max (G17C).

Measures steady-state decode tok/s and prefill (prompt-processing) tok/s with
scripts/bench_decode.py at one or more context sizes, and proves from the
backend's own dispatch trace that the NAX cooperative-matrix kernels (the
M5's neural accelerators, `Nax` in the kernel name) ran in the prefill and
decode windows of the run.

One run per context:
  1. bench_decode.py (same pinned-length, EOS-suppressed, provenance-gated
     procedure every receipt row uses) prints one JSON result line with
     decode_tps, prefill_tps, prefill_s, prompt_tokens and ids_sha256_16.
  2. One traced probe pass per context runs stream_generate under
     MLX_OMARCHY_TRACE_DISPATCH=1 with host markers around the prefill and
     decode windows; the `[rtmod] DISPATCH kernel=<id>` lines are mapped to
     names through the *installed wheel's own* compute.h enum and split by
     window.

Output: one JSON line per (context, replicate) on stdout and in --out NDJSON:

  {"engine": "bench_nax_decode_prefill", "ctx": 128, "prompt_tokens": 132,
   "decode_tps": ..., "prefill_tps": ..., "prefill_s": ...,
   "ids_sha256_16": "...", "device": "Apple M5 Max (G17C B1)",
   "nax_prefill_dispatches": N, "nax_decode_dispatches": N,
   "nax_kernel_counts": {"QmmPrefillCoopmat16NaxBF16": {"prefill": N,
   "decode": 0}}, "nax_verified": true, "provenance": "provenance: ..."}

On Linux the omarchy GPU backend is required (caps_sim_guard refuses
simulated devices) and the device/driver identity is read from
`mlx-omarchy-info --json`. On macOS the same script measures the same fields
with upstream MLX (Metal); the NAX trace fields are null there because the
Metal backend has no [rtmod] trace, and the device name comes from Metal.
`--require-device` (default "Apple M5 Max") fails closed: when no device
name can be read it refuses with exit 3 instead of emitting rows labelled
"unknown" under a pin nobody checked. Pass `--require-device ''` to run on
another chip.

Run on the M5 Max with the installed omarchy-mlx venv (the env lines are the
system-aurora ICD selection; the Dec-3 release wheel predates the Dec-15
`asahi_icd` -> `aurora_icd` rename and its packaged private ICD fails to
load on this host):

  VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/aurora_icd.aarch64.json \
  MLX_OMARCHY_FOREIGN_ICD=/usr/share/vulkan/icd.d/aurora_icd.aarch64.json \
  MLX_DISABLE_COMPILE=1 \
  /usr/lib/omarchy-mlx/venv/bin/python scripts/bench_nax_decode_prefill.py \
      --model <snapshot dir> --ctx 128 512 --tokens 128 --require-nax \
      --out result.ndjson

Self-test (no GPU, no mlx):
  python3 scripts/bench_nax_decode_prefill.py --self-test
"""
import argparse
import json
import os
import platform
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
BENCH_DECODE = SCRIPT_DIR / "bench_decode.py"

# Base sentence, the same one bench/macos/m3-macos-baseline.sh uses for its
# Linux-reference digest arm (transistor prompt + chat template).
BASE_SENTENCE = ("Explain how a transistor can function as a switch in a "
                 "simple circuit. ")

# Chat-template overhead in tokens (a rough budget so prompt_tokens lands
# near ctx; the measured prompt_tokens is what every row reports).
CHAT_OVERHEAD_TOKENS = 16
CHARS_PER_TOKEN = 4

MARK_RE = re.compile(r"^\[naxbench\] MARK (\w+) (\d+)$")
NOTE_RE = re.compile(r"^\[naxbench\] (\w+) (.*)$")
DISPATCH_RE = re.compile(r"\[rtmod\] DISPATCH kernel=(-?\d+) count=(\d+)")

# The mark that opens a phase owns every dispatch printed after it.
PHASE_AFTER_MARK = {
    "load_start": "load",
    "load_done": "load",
    "prefill_start": "prefill",
    "decode_start": "decode",
    "decode_done": "done",
}

# Child probe: loads the model, runs one stream_generate with host markers
# on the same stderr stream the backend's trace prints to, so dispatch lines
# land inside the window (load / prefill / decode) that produced them.
NAX_PROBE_CHILD = r'''
import os, sys, time
def mark(label):
    sys.stderr.write("[naxbench] MARK %s %d\n" % (label, time.monotonic_ns()))
    sys.stderr.flush()
def note(label, value):
    sys.stderr.write("[naxbench] %s %s\n" % (label, value))
    sys.stderr.flush()

model_path, prompt_text, n_tokens, raw_prompt = (
    sys.argv[1], sys.argv[2], int(sys.argv[3]), sys.argv[4] == "1")
os.environ.setdefault("MLX_OMARCHY_DEFER_TOKENS", "0")

import mlx.core as mx
note("MLXPKG", os.path.dirname(os.path.abspath(mx.__file__)))
try:
    di = mx.device_info()
    note("DEV", di.get("device_name", "unknown") if hasattr(di, "get") else str(di))
except Exception:
    try:
        note("DEV", mx.metal.device_info().get("device_name", "unknown"))
    except Exception:
        note("DEV", "unknown")

mark("load_start")
from mlx_lm.utils import load
from mlx_lm.generate import stream_generate
model, tokenizer = load(model_path)
mark("load_done")

prompt = prompt_text
if not raw_prompt and hasattr(tokenizer, "apply_chat_template"):
    prompt = tokenizer.apply_chat_template(
        [{"role": "user", "content": prompt_text}], add_generation_prompt=True)
if isinstance(prompt, str):
    add_special = (getattr(tokenizer, "bos_token", None) is None
                   or not prompt.startswith(tokenizer.bos_token))
    prompt = tokenizer.encode(prompt, add_special_tokens=add_special)
prompt_ids = mx.array(prompt)
tokenizer.eos_token_ids = set()

mark("prefill_start")
n = 0
for _resp in stream_generate(model, tokenizer, prompt_ids,
                             max_tokens=n_tokens):
    if n == 0:
        mark("decode_start")
    n += 1
mark("decode_done")
note("TOKENS", n)
'''


def parse_kernel_names(header_path):
    """Enum-order kernel names from a ComputeKernel header (same rules as
    scripts/profile_analyze.py)."""
    names = []
    pattern = re.compile(r"^\s{2}(\w+),\s*(?://.*)?$")
    inside = False
    with open(header_path, "r", encoding="utf-8") as f:
        for line in f:
            if "enum class ComputeKernel" in line:
                inside = True
                continue
            if inside:
                m = pattern.match(line)
                if m:
                    names.append(m.group(1))
                elif "};" in line:
                    break
    return names


def is_nax_kernel(name):
    return "nax" in name.lower()


def build_prompt(ctx_tokens, base=BASE_SENTENCE):
    """Deterministic ~ctx-token prompt text: the base sentence tiled to the
    requested context (chat-template overhead budgeted out). The measured
    prompt_tokens from bench_decode is what every row reports."""
    target_chars = max(len(base), int((ctx_tokens - CHAT_OVERHEAD_TOKENS)
                                      * CHARS_PER_TOKEN))
    reps = max(1, target_chars // len(base))
    return (base * reps).strip()


def parse_nax_trace(text, kernel_names):
    """Split dispatch counts by phase and count NAX kernels per phase.

    text is the combined probe stderr (MARK lines + [rtmod] DISPATCH lines).
    kernel_names is the enum-order list from the installed wheel's own
    compute.h. Dispatch lines outside a mark window are ignored for the
    prefill/decode split (counted in "other").
    """
    phase = "load"
    totals = {}
    by_kernel = {}
    notes = {}
    for line in text.splitlines():
        stripped = line.strip()
        m = MARK_RE.match(stripped)
        if m:
            phase = PHASE_AFTER_MARK.get(m.group(1), phase)
            continue
        m = DISPATCH_RE.search(line)
        if m:
            kid = int(m.group(1))
            totals[phase] = totals.get(phase, 0) + 1
            key = (phase, kid)
            by_kernel[key] = by_kernel.get(key, 0) + 1
            continue
        m = NOTE_RE.match(stripped)
        if m:
            notes.setdefault(m.group(1), m.group(2))

    def kname(kid):
        if 0 <= kid < len(kernel_names):
            return kernel_names[kid]
        return f"kernel_{kid}"

    nax_counts = {}
    nax_prefill = 0
    nax_decode = 0
    for (ph, kid), n in by_kernel.items():
        name = kname(kid)
        if not is_nax_kernel(name):
            continue
        if ph == "prefill":
            nax_prefill += n
        elif ph == "decode":
            nax_decode += n
        if ph in ("prefill", "decode"):
            entry = nax_counts.setdefault(name, {"prefill": 0, "decode": 0})
            entry[ph] += n
    tokens = notes.get("TOKENS")
    return {
        "nax_prefill_dispatches": nax_prefill,
        "nax_decode_dispatches": nax_decode,
        "nax_kernel_counts": dict(sorted(nax_counts.items())),
        "prefill_dispatches": totals.get("prefill", 0),
        "decode_dispatches": totals.get("decode", 0),
        "device": notes.get("DEV"),
        "mlxpkg": notes.get("MLXPKG"),
        "tokens": int(tokens) if tokens and tokens.isdigit() else None,
    }


def find_compute_header(mlxpkg):
    if not mlxpkg:
        return None
    p = Path(mlxpkg) / "include" / "mlx" / "backend" / "omarchy" / "compute.h"
    return str(p) if p.is_file() else None


def parse_bench_decode_line(stdout):
    """Last JSON line carrying engine=bench_decode from bench_decode's
    output, or None."""
    payload = None
    for line in stdout.splitlines():
        line = line.strip()
        if not line.startswith("{"):
            continue
        try:
            obj = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(obj, dict) and obj.get("engine") == "bench_decode":
            payload = obj
    return payload


def run_bench_decode(model, prompt, tokens, warmup, raw_prompt, timeout):
    env = dict(os.environ)
    env["MLX_DISABLE_COMPILE"] = "1"
    env["MLX_OMARCHY_DEFER_TOKENS"] = "0"
    cmd = [sys.executable, str(BENCH_DECODE), "--model", model,
           "--prompt", prompt, "--tokens", str(tokens),
           "--warmup-tokens", str(warmup), "--temp", "0", "--seed", "0"]
    if raw_prompt:
        cmd.append("--raw-prompt")
    proc = subprocess.run(cmd, capture_output=True, text=True, env=env,
                          timeout=timeout, check=False)
    payload = parse_bench_decode_line(proc.stdout)
    return proc, payload


def run_probe(model, prompt, probe_tokens, raw_prompt, timeout):
    env = dict(os.environ)
    env["MLX_OMARCHY_TRACE_DISPATCH"] = "1"
    env["MLX_DISABLE_COMPILE"] = "1"
    cmd = [sys.executable, "-c", NAX_PROBE_CHILD, model, prompt,
           str(probe_tokens), "1" if raw_prompt else "0"]
    proc = subprocess.run(cmd, capture_output=True, text=True, env=env,
                          timeout=timeout, check=False)
    return proc


def device_requirement_refusal(require_device, device):
    """Why a --require-device request cannot be honoured, or None when it
    can. The check runs only against a device name that was actually read:
    an unknown device never passes, because that would emit rows labelled
    "unknown" under a pin nobody checked. An empty request disables it."""
    if not require_device:
        return None
    if device is None:
        return (f"--require-device {require_device!r} cannot be checked: "
                f"the device name could not be read")
    if require_device not in device:
        return f"device {device!r} does not contain {require_device!r}"
    return None


def query_metal_device_name():
    """Device name on macOS, read in a child process so this script stays
    importable without mlx. None when it cannot be read."""
    code = ("import json, mlx.core as mx\n"
            "print(json.dumps((mx.metal.device_info() or {}).get('device_name')))\n")
    try:
        out = subprocess.run([sys.executable, "-c", code], capture_output=True,
                             text=True, timeout=120, check=False)
    except (OSError, subprocess.SubprocessError):
        return None
    lines = out.stdout.strip().splitlines()
    if out.returncode != 0 or not lines:
        return None
    try:
        name = json.loads(lines[-1])
    except json.JSONDecodeError:
        return None
    return name if isinstance(name, str) and name else None


def query_mlx_omarchy_info():
    exe = shutil.which("mlx-omarchy-info")
    if not exe:
        return None
    try:
        out = subprocess.run([exe, "--json"], capture_output=True, text=True,
                             timeout=60, check=False)
    except (OSError, subprocess.SubprocessError):
        return None
    if out.returncode == 0 and out.stdout.strip().startswith("{"):
        try:
            return json.loads(out.stdout)
        except json.JSONDecodeError:
            return None
    return None


def load_average():
    try:
        return os.getloadavg()
    except OSError:
        return None


def self_test():
    # 1. prompt tiler: grows with ctx, deterministic.
    p128, p512 = build_prompt(128), build_prompt(512)
    assert len(p512) > len(p128) > 100
    assert build_prompt(128) == p128
    print("self-test: prompt tiler ok")

    # 2. kernel-name parser over the repo compute.h when present.
    repo_h = SCRIPT_DIR.parent / "overlay" / "mlx" / "backend" / "omarchy" / "compute.h"
    if repo_h.is_file():
        names = parse_kernel_names(str(repo_h))
        assert names and names[0] == "ElementwiseF32", names[:3]
        assert any(is_nax_kernel(n) for n in names)
        print(f"self-test: compute.h parses {len(names)} kernels, "
              f"{sum(1 for n in names if is_nax_kernel(n))} NAX")

    # 3. NAX split from a synthetic trace: ids -> names from a stub list.
    names = ["ElementwiseF32", "QmmPrefillCoopmat16NaxBF16",
             "MatmulF16Coopmat16Nax", "CastBF16F32"]
    lines = [
        "[naxbench] DEV Apple M5 Max (G17C B1)",
        "[naxbench] MLXPKG /stub/mlx",
        "[naxbench] MARK load_start 1",
        "[rtmod] DISPATCH kernel=0 count=8 gx=1 gy=1 gz=1",
        "[naxbench] MARK prefill_start 2",
        "[rtmod] DISPATCH kernel=1 count=8 gx=4 gy=1 gz=1",
        "[rtmod]   bind[0] off=0 range=64 alloc=64",
        "[rtmod] DISPATCH kernel=2 count=8 gx=4 gy=1 gz=1",
        "[rtmod] DISPATCH kernel=1 count=8 gx=4 gy=1 gz=1",
        "[naxbench] MARK decode_start 3",
        "[rtmod] DISPATCH kernel=2 count=1 gx=1 gy=1 gz=1",
        "[rtmod] DISPATCH kernel=0 count=1 gx=1 gy=1 gz=1",
        "[rtmod] DISPATCH kernel=2 count=1 gx=1 gy=1 gz=1",
        "[naxbench] MARK decode_done 4",
        "[rtmod] DISPATCH kernel=0 count=1 gx=1 gy=1 gz=1",
    ]
    r = parse_nax_trace("\n".join(lines), names)
    assert r["nax_prefill_dispatches"] == 3, r
    assert r["nax_decode_dispatches"] == 2, r
    assert r["nax_kernel_counts"]["QmmPrefillCoopmat16NaxBF16"] == {
        "prefill": 2, "decode": 0}, r
    assert r["nax_kernel_counts"]["MatmulF16Coopmat16Nax"] == {
        "prefill": 1, "decode": 2}, r
    assert r["prefill_dispatches"] == 3 and r["decode_dispatches"] == 3, r
    assert r["device"] == "Apple M5 Max (G17C B1)"
    print("self-test: NAX trace split ok")

    # 4. --require-device fails closed: an unread device never passes a pin.
    assert device_requirement_refusal("", None) is None
    assert device_requirement_refusal(None, None) is None
    assert "could not be read" in device_requirement_refusal("Apple M5 Max", None)
    assert device_requirement_refusal("Apple M5 Max", "Apple M5 Max (G17C B1)") is None
    assert "does not contain" in device_requirement_refusal("Apple M5 Max", "Apple M1")
    print("self-test: --require-device fails closed ok")

    # 5. bench_decode result-line parser.
    # 4. bench_decode result-line parser.
    line = json.dumps({"engine": "bench_decode", "decode_tps": 67.97,
                       "prefill_tps": 611.36, "prefill_s": 0.209,
                       "prompt_tokens": 128, "ids_sha256_16": "a06a52f5c47a6b4a",
                       "device": "unknown"})
    payload = parse_bench_decode_line("noise\n" + line + "\n")
    assert payload["decode_tps"] == 67.97 and payload["prefill_tps"] == 611.36
    assert parse_bench_decode_line("nothing here") is None
    print("self-test: bench_decode line parser ok")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=None)
    ap.add_argument("--ctx", type=int, nargs="+", default=[128, 512],
                    help="context sizes (target prompt tokens)")
    ap.add_argument("--tokens", type=int, default=128,
                    help="pinned decode token count per measurement")
    ap.add_argument("--reps", type=int, default=1)
    ap.add_argument("--warmup-tokens", type=int, default=4)
    ap.add_argument("--probe-tokens", type=int, default=4,
                    help="tokens generated in the traced NAX probe pass")
    ap.add_argument("--raw-prompt", action="store_true")
    ap.add_argument("--out", default=None, help="NDJSON output path")
    ap.add_argument("--require-device", default="Apple M5 Max",
                    help="refuse unless the device name contains this "
                         "(empty string disables the check)")
    ap.add_argument("--require-nax", action="store_true",
                    help="exit 3 if no NAX kernel dispatch is seen on Linux")
    ap.add_argument("--probe-trace", default=None,
                    help="write the filtered probe trace (MARK + DISPATCH "
                         "lines) to this file for the receipt")
    ap.add_argument("--timeout", type=int, default=1800)
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args()

    if args.self_test:
        self_test()
        return

    if not args.model:
        ap.error("--model is required (mlx_lm model path)")

    sys.path.insert(0, str(SCRIPT_DIR))
    import caps_sim_guard
    caps_sim_guard.refuse_if_simulated("bench_nax_decode_prefill")

    from mlx_provenance import ProvenanceRefusal, installed_provenance, provenance_line
    try:
        prov = installed_provenance()
        if prov.get("verified") == "mismatch":
            raise ProvenanceRefusal(prov.get("mismatch"))
    except ProvenanceRefusal as exc:
        print(f"REFUSING TO EMIT NUMBERS: {exc}", file=sys.stderr)
        sys.exit(3)
    print(provenance_line(prov))
    if prov.get("verified") == "no-mlx":
        print("mlx is not importable in this interpreter; cannot benchmark.",
              file=sys.stderr)
        sys.exit(2)

    info = query_mlx_omarchy_info()
    device = (info or {}).get("device_name")
    if device is None and platform.system() != "Linux":
        # No mlx-omarchy-info off Linux; the Metal device name is the pin's
        # subject there.
        device = query_metal_device_name()
    refusal = device_requirement_refusal(args.require_device, device)
    if refusal:
        print(f"REFUSING: {refusal}", file=sys.stderr)
        sys.exit(3)

    print(f"device: {device or 'unknown'}"
          + (f" driver: {info.get('driver_info')}" if info else "")
          + (f" icd: {info.get('icd_path')}" if info else ""))

    rows = []
    nax_missing = False
    for ctx in args.ctx:
        prompt = build_prompt(ctx)
        probe_result = None
        for rep in range(args.reps):
            load_before = load_average()
            t0 = time.time()
            proc, payload = run_bench_decode(args.model, prompt, args.tokens,
                                             args.warmup_tokens,
                                             args.raw_prompt, args.timeout)
            if payload is None:
                print(proc.stdout[-2000:], file=sys.stderr)
                print(proc.stderr[-2000:], file=sys.stderr)
                print(f"bench_decode produced no result line for ctx={ctx} "
                      f"(rc={proc.returncode})", file=sys.stderr)
                sys.exit(4)

            if probe_result is None:
                pproc = run_probe(args.model, prompt, args.probe_tokens,
                                  args.raw_prompt, args.timeout)
                if args.probe_trace:
                    keep = [
                        line for line in (pproc.stdout + pproc.stderr)
                        .splitlines()
                        if MARK_RE.match(line.strip())
                        or DISPATCH_RE.search(line)
                    ]
                    with open(args.probe_trace, "a", encoding="utf-8") as tf:
                        tf.write(f"# ctx={ctx} rc={pproc.returncode}\n")
                        tf.write("\n".join(keep) + "\n")
                header = find_compute_header(_mlxpkg_from_trace(pproc.stderr))
                names = parse_kernel_names(header) if header else []
                probe_result = parse_nax_trace(pproc.stdout + pproc.stderr,
                                               names)
                probe_result.pop("mlxpkg", None)
                if probe_result.get("device") is None and device is not None:
                    probe_result["device"] = device
                if platform.system() != "Linux":
                    # Metal has no [rtmod] trace: NAX fields are not claimed.
                    probe_result["nax_prefill_dispatches"] = None
                    probe_result["nax_decode_dispatches"] = None
                    probe_result["nax_kernel_counts"] = None
                if platform.system() == "Linux" and not (
                        (probe_result.get("nax_prefill_dispatches") or 0)
                        + (probe_result.get("nax_decode_dispatches") or 0)):
                    nax_missing = True

            row = {
                "engine": "bench_nax_decode_prefill",
                "ctx": ctx,
                "rep": rep,
                "prompt_tokens": payload.get("prompt_tokens"),
                "decode_tps": payload.get("decode_tps"),
                "prefill_tps": payload.get("prefill_tps"),
                "prefill_s": payload.get("prefill_s"),
                "generated": payload.get("generated"),
                "ids_sha256_16": payload.get("ids_sha256_16"),
                "ids_first": payload.get("ids_first"),
                "ids_last": payload.get("ids_last"),
                "device": device or probe_result.get("device"),
                "driver": (info or {}).get("driver_info"),
                "icd": (info or {}).get("icd_path"),
                "api_version": (info or {}).get("api_version"),
                "nax_prefill_dispatches":
                    probe_result.get("nax_prefill_dispatches"),
                "nax_decode_dispatches":
                    probe_result.get("nax_decode_dispatches"),
                "nax_kernel_counts": probe_result.get("nax_kernel_counts"),
                "prefill_dispatches": probe_result.get("prefill_dispatches"),
                "decode_dispatches": probe_result.get("decode_dispatches"),
                "nax_verified": bool(
                    probe_result.get("nax_prefill_dispatches") is not None
                    and (probe_result.get("nax_prefill_dispatches") or 0)
                    + (probe_result.get("nax_decode_dispatches") or 0) > 0),
                "wall_s": round(time.time() - t0, 2),
                "loadavg_before": [round(x, 2) for x in load_before]
                if load_before else None,
                "loadavg_after": [round(x, 2) for x in os.getloadavg()],
                "provenance": provenance_line(prov),
            }
            rows.append(row)
            line = json.dumps(row, sort_keys=True)
            print(line, flush=True)
            if args.out:
                with open(args.out, "a", encoding="utf-8") as out_fh:
                    out_fh.write(line + "\n")
            print(f"naxbench ctx={ctx} prompt_tokens={row['prompt_tokens']} "
                  f"decode={row['decode_tps']} tok/s "
                  f"prefill={row['prefill_tps']} tok/s "
                  f"nax_pf={row['nax_prefill_dispatches']} "
                  f"nax_dec={row['nax_decode_dispatches']}")
    if args.require_nax and nax_missing:
        print("REQUIRED NAX kernels did not appear in the dispatch trace",
              file=sys.stderr)
        sys.exit(3)


def _mlxpkg_from_trace(text):
    m = re.search(r"^\[naxbench\] MLXPKG (.+)$", text, re.MULTILINE)
    return m.group(1).strip() if m else None


if __name__ == "__main__":
    main()
