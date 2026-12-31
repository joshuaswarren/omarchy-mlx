#!/usr/bin/env python3
"""Run and grade the M5 Max GPU Compute AI category: llama.cpp Vulkan against Metal (Python 3.11+).

Use docs/parity-benchmark-runbooks.md through staging the pinned tools on
both boots, including localbench on macOS. The workload is the chart's GPU
AI leg: llama-bench from llama.cpp b12651 on SmolLM3 3B Q4_K_M, every layer
offloaded, -t 4 --poll 0 -fa 1, a 512-token prompt and 128 generated tokens
in tokens/s. Vulkan serves Omarchy and Metal serves macOS, each through the
pinned Mac Lab bench-4 runner of its own system.

    ./llama.py macos "$BASE"        # then copy macos/ without symlinks
    ./llama.py omarchy "$BASE"      # with macos/ in this boot's BASE
    ./llama.py score "$BASE" > gpu.json   # replay both captures, no llama-bench or downloads

Omarchy refuses a missing or software Vulkan device, a partial offload, a
device that does not reopen with the same identity, and an inherited
VK_DRIVER_FILES. omarchy and score print the paired receipt as JSON, then
grade it against the M4 chart: exit 0 when the geometric mean of the two
Omarchy/macOS ratios reached 101.3%, 1 on a measured miss, 2 on invalid
input, a failed or an incomplete run. Keep the capture tree private.
"""

import argparse
import contextlib
import datetime
import fcntl
import hashlib
import json
import math
import os
import platform
import re
import signal
import subprocess
import sys
import tempfile
from decimal import Decimal, DecimalException
from fractions import Fraction
from pathlib import Path

import maclab
import run
from maclab import check_conditions, read_json
from parity_gate import M4_TARGETS

HERE = Path(__file__).resolve().parent
METRICS = ("llama-prompt-gpu", "llama-gen-gpu")
API = {"macos": "Metal", "omarchy": "Vulkan"}
OUTPUT = {"macos": "json", "omarchy": "jsonl"}  # each pinned runner's own format
TOKENS = {"llama-prompt-gpu": (512, 0), "llama-gen-gpu": (0, 128)}
LABELS = {"llama-prompt-gpu": "prompt pp512", "llama-gen-gpu": "generation tg128"}
TARGET = M4_TARGETS["GPU Compute"]
SCHEMA = "omarchy-mlx.par-m5-gpu-llama/1"
VERSION = "b12651"
MODEL_VERSION = "SmolLM3-3B"
QUANTIZATION = "Q4_K_M"
MODEL_SHA256 = "8334b850b7bd46238c16b0c550df2138f0889bf433809008cc17a8b05761863e"
GPU_FLAGS = ["-ngl", "999", "-t", "4", "--poll", "0", "-fa", "1"]
CHIP = "Apple M5 Max"
MACOS = {"os": "27.2.1", "hw_model": "Mac17,11", "chip": CHIP, "cpus": "18",
         "memsize": "137438953472"}
DEVICE = re.compile(r"Apple M5 Max(?: \(G17C[^)]*\))?")
DRIVERS = ("Borealis", "Honeykrisp", "Aurora")
SOFTWARE = re.compile(r"llvmpipe|lavapipe|swrast|swiftshader|softpipe|software|\bcpu\b", re.IGNORECASE)
OFFLOADED = re.compile(r"offloaded (\d+)/(\d+) layers to GPU")
ICD_DIRS = ("usr/share/vulkan/icd.d", "etc/vulkan/icd.d")
SCRUB = ("VK_", "GGML_", "LLAMA_")  # an inherited device or driver selection


def spec_from(base):
    """The staged Mac Lab runner and bench-4 manifest, verified before use."""
    bench = base / "omarchy-maclab/internal/agent/tests/bench"
    path, digest, _ = maclab.BENCH4
    raw = (bench / path).read_bytes()
    if hashlib.sha256(raw).hexdigest() != digest:
        raise ValueError("wrong bench-4 manifest")
    return maclab.runner((bench / "bench.py").read_bytes()), json.loads(raw)


def check_spec(spec, metrics):
    """The chart's GPU AI workload exactly; anything else is not this benchmark.
    Returns the workload both receipts describe and score compares."""
    files = {side: {f["id"]: f for f in spec["files"][side]} for side in API}
    for m in metrics:
        if (
            m["category"] != "AI"
            or m["version"] != VERSION
            or m["unit"] != "tokens/s"
            or m["direction"] != "higher"
            or m["api_differs"] is not True
            or m["omarchy"] != {"api": API["omarchy"], "files": ["llama.cpp", "llama-model"]}
            or m["macos"] != {"api": API["macos"], "files": ["llama.cpp", "llama-model"]}
            or m["settings"]["all_layers_offloaded"] is not True
            or (
                int(m["settings"].get("prompt_tokens", 0)),
                int(m["settings"].get("generated_tokens", 0)),
            )
            != TOKENS[m["id"]]
        ):
            raise ValueError(f"bench-4's {m['id']} is not the llama.cpp {VERSION} GPU workload")
    for side in API:
        if not {"llama.cpp", "llama-model"} <= files[side].keys():
            raise ValueError(f"bench-4 stages no llama.cpp for {side}")
        tool, model = files[side]["llama.cpp"], files[side]["llama-model"]
        if (
            tool["version"] != VERSION
            or tool["entry"] != f"llama-{VERSION}/llama-bench"
            or model["version"] != MODEL_VERSION
            or model["sha256"] != MODEL_SHA256
        ):
            raise ValueError(f"bench-4's {side} llama.cpp or model is not the pinned one")
    same = ("version", "url", "sha256", "size")
    if {k: files["macos"]["llama-model"][k] for k in same} != {
        k: files["omarchy"]["llama-model"][k] for k in same
    }:
        raise ValueError("bench-4 stages a different model on each system")
    return {
        "tool": "llama-bench",
        "llama_cpp": VERSION,
        "model": {
            "version": MODEL_VERSION,
            "quantization": QUANTIZATION,
            "sha256": MODEL_SHA256,
            "size": files["omarchy"]["llama-model"]["size"],
        },
        "tarball_sha256": {side: files[side]["llama.cpp"]["sha256"] for side in API},
        # What each pinned runner runs, literally, with its own output format:
        # the Linux runner once per metric, the macOS runner once for both.
        "argv": {
            "omarchy": [
                ["llama-bench", "-m", "<model>", "-p", str(p), "-n", str(n), *GPU_FLAGS,
                 "-o", OUTPUT["omarchy"], "-v"]
                for p, n in TOKENS.values()
            ],
            "macos": [
                ["llama-bench", "-m", "<model>", "-p", "512", "-n", "128", *GPU_FLAGS,
                 "-o", OUTPUT["macos"], "-v"]
            ],
        },
    }


def workload_from(base):
    lab, spec = spec_from(base)
    return check_spec(spec, lab.selected(spec, "full", METRICS))


def vulkan_devices(text):
    """vulkaninfo --summary: one record per GPU, the keys it prints."""
    devices, current = [], None
    for line in text.splitlines():
        if re.fullmatch(r"GPU\d+:", line):
            current = {}
            devices.append(current)
        elif current is not None and "=" in line:
            key, _, value = line.partition("=")
            key = key.strip()
            if key in ("deviceName", "driverName", "driverInfo", "apiVersion", "deviceType"):
                current[key] = value.strip()
    return devices


def is_max(device):
    """An M5 Max G17C behind its own driver: the loader's record or our own."""
    name = device.get("device_name", device.get("deviceName", ""))
    driver = device.get("driver_name", device.get("driverName"))
    kind = device.get("device_type", device.get("deviceType"))
    return (
        DEVICE.fullmatch(name) is not None
        and not SOFTWARE.search(name)
        and driver in DRIVERS
        and kind == "PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU"
    )


def apple_gpu(devices):
    for d in devices:
        if is_max(d):
            return {"device_name": d["deviceName"], "driver_name": d["driverName"],
                    "driver_info": d.get("driverInfo"), "api_version": d.get("apiVersion"),
                    "device_type": d["deviceType"]}
    return None


def icd_manifests(host):
    return sorted(
        os.path.basename(p)
        for directory in ICD_DIRS
        for p in host.glob(f"{directory}/*.json")
    )


def vulkan_identity(host):
    if not host.which("vulkaninfo"):
        raise ValueError("vulkaninfo is required to identify the Vulkan device")
    r = host.run(["vulkaninfo", "--summary"], timeout=60)
    gpu = apple_gpu(vulkan_devices(r.out)) if r.code == 0 else None
    if gpu is None:
        raise ValueError("expected the M5 Max G17C Vulkan device")
    gpu["icd"] = icd_manifests(host)
    return gpu


def valid_trace(trace):
    """Device 0 and every offload count from llama-bench -v: complete, or None.
    One full offload per metric, on the M5 Max behind its own driver."""
    line = trace.get("device") if isinstance(trace, dict) else None
    off = trace.get("offloaded") if isinstance(trace, dict) else None
    name = DEVICE.search(line) if isinstance(line, str) else None
    if (
        not isinstance(line, str)
        or not re.fullmatch(r"ggml_vulkan: 0 = .+", line)
        or name is None  # the M5 Max G17C is device 0
        or SOFTWARE.search(line)  # never llvmpipe or another software device
        or not isinstance(off, list)
        or len(off) != len(METRICS)
        or any(
            not isinstance(pair, list)
            or len(pair) != 2
            or any(not whole(n) for n in pair)
            or Decimal(a) != Decimal(b)
            or a <= 0
            for pair in off
            for a, b in (pair,)
        )
    ):
        return None
    return trace


def whole(n):
    """An int, or a Decimal read from json that is one; never a bool."""
    return (isinstance(n, int) and not isinstance(n, bool)) or (
        isinstance(n, Decimal) and n == n.to_integral_value()
    )


def offload_trace(text):
    """The trace of every llama-bench run in the private log, or None on a fallback."""
    device = re.search(r"ggml_vulkan: 0 = .+", text)
    off = [[int(a), int(b)] for a, b in OFFLOADED.findall(text)]
    if device is None or not off:
        return None
    return valid_trace({"device": device.group(0).strip(), "offloaded": off})


def metal_trace(text):
    """What the macOS runner's log says about Metal; its own verdict is authoritative."""
    device = re.search(r"Device name:\s*(.+)", text)
    off = [[int(a), int(b)] for a, b in OFFLOADED.findall(text)]
    if device is None or not off or any(a != b or a <= 0 for a, b in off):
        return None
    return {"device": device.group(1).strip(), "offloaded": off}


def log_text(log):
    """The private command.log a runner has written so far."""
    log.flush()
    name = getattr(log, "name", None)
    return Path(name).read_text(errors="replace") if isinstance(name, (str, os.PathLike)) else ""


def displays(host):
    edp = [host.read(rel) for rel in host.glob("sys/class/drm/card*-eDP-*/status")]
    external = sum(
        host.read(rel) == "connected" for rel in host.glob("sys/class/drm/card*-DP-*/status")
    )
    return {"edp": edp, "external": external}


def package_versions(*names):
    try:
        out = subprocess.check_output(
            ["pacman", "-Q", *names], text=True, timeout=10, stderr=subprocess.DEVNULL
        )
    except (OSError, subprocess.SubprocessError):
        return {}
    return dict(line.split() for line in out.splitlines() if len(line.split()) == 2)


def git_source(here):
    """HEAD of a clean benchmark checkout: the commit both sides run from."""

    def output(*cmd):
        return subprocess.check_output(
            cmd, cwd=here, text=True, timeout=10, stderr=subprocess.DEVNULL
        ).strip()

    if output("git", "status", "--porcelain", "--", "."):
        raise ValueError("capture from a clean benchmark checkout")
    source = output("git", "rev-parse", "HEAD")
    if not re.fullmatch("[0-9a-f]{40}", source):
        raise ValueError("no source commit in this checkout")
    return source


def macos_identity(here):
    if platform.system() != "Darwin" or platform.machine() != "arm64":
        raise ValueError("requires native arm64 macOS on the M5 Max")
    facts = {
        "os": ["sw_vers", "-productVersion"],
        "hw_model": ["sysctl", "-n", "hw.model"],
        "chip": ["sysctl", "-n", "machdep.cpu.brand_string"],
        "cpus": ["sysctl", "-n", "hw.physicalcpu"],
        "memsize": ["sysctl", "-n", "hw.memsize"],
    }
    got = {k: subprocess.check_output(cmd, text=True, timeout=10).strip() for k, cmd in facts.items()}
    if got != MACOS:
        raise ValueError(f"expected the 14-inch M5 Max on macOS {MACOS['os']}: {got}")
    return {**got, "source": git_source(here)}


@contextlib.contextmanager
def scrubbed():
    """Drop an inherited Vulkan or llama.cpp selection for the run, then put it back.
    The loader's default search and the runner's own flags decide the device."""
    saved = {k: os.environ.pop(k) for k in list(os.environ) if k.startswith(SCRUB)}
    try:
        yield
    finally:
        os.environ.update(saved)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def plain(value):
    """Decimals from read_json as json numbers, recursively."""
    if isinstance(value, Decimal):
        return int(value) if value == value.to_integral_value() else float(value)
    if isinstance(value, dict):
        return {k: plain(v) for k, v in value.items()}
    if isinstance(value, list):
        return [plain(v) for v in value]
    return value


def linux(base, out, log):
    run.check_host(base)
    lab, spec = spec_from(base)
    metrics = lab.selected(spec, "full", METRICS)
    workload = check_spec(spec, metrics)
    cache = base / "artifacts"
    maclab.prepare(cache, spec, metrics, offline=True)
    host = lab.Host()
    if host.cpus() != 18:
        raise ValueError("requires all 18 CPU cores")
    conditions = run.conditions(lab, host)
    conditions["set"] = spec["set"]
    check_conditions(conditions, "omarchy")
    run.save(out / "bench-conditions.json", conditions)
    info = {
        "chip": CHIP,
        "kernel": platform.release(),
        "source": git_source(HERE),
        "maclab": maclab.COMMIT,
        "api": API["omarchy"],
        "workload": workload,
        "command": "python3 benchmarks/par-m5/llama.py omarchy <base>",
        **package_versions("mesa-aurora", "vulkan-aurora"),
    }
    rows = []
    with scrubbed():
        info["vulkan"] = vulkan_identity(host)
        info["displays"] = displays(host)
        info["temp_c_before"] = lab.cpu_temp(host)
        with tempfile.TemporaryDirectory(dir=base) as work:
            ctx = lab.Ctx(host, spec, cache, Path(work), log=log)
            try:
                lab.run_list(metrics, ctx, cool=lab.cool_down, out=rows)
            finally:
                run.save(out / "bench.json", rows)
        info["temp_c_after"] = lab.cpu_temp(host)
        info["trace"] = offload_trace(log_text(log))
        try:
            # Reopen: the same G17C behind the same driver after the last submit.
            reopened = vulkan_identity(host)
        except ValueError:
            reopened = None
    info["reopened"] = reopened == info["vulkan"]
    info["bench_sha256"] = digest(out / "bench.json")
    run.save(out / "gpu.json", info)
    if not run.complete(metrics, rows) or info["trace"] is None:
        raise ValueError("incomplete GPU run; inspect bench.json and the private command.log")
    if not info["reopened"]:
        raise ValueError("Vulkan device did not reopen with the same identity")


def macos(base, out, log):
    identity = macos_identity(HERE)
    workload = workload_from(base)
    (out / "artifacts").symlink_to(base / "artifacts")
    cmd = [base / "localbench", out, *METRICS]
    with (base / "macos/assets.json").open() as assets:
        subprocess.run(
            cmd, stdin=assets, stdout=log, stderr=log, timeout=3660, check=True
        )
    run.save(out / "gpu.json", {
        **identity,
        "maclab": maclab.COMMIT,
        "api": API["macos"],
        "workload": workload,
        "command": "python3 benchmarks/par-m5/llama.py macos <base>",
        "trace": metal_trace(log_text(log)),
        "bench_sha256": digest(out / "bench.json"),
    })


def capture(base, side):
    if os.geteuid() == 0:
        raise ValueError("use the desktop user, not root")
    out = base / side / "gpu"
    with open("/tmp/m1-gpu.lock", "a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        out.mkdir(mode=0o700)
        with (out / "command.log").open("x") as log:
            runner = macos if side == "macos" else linux
            runner(base, out, log)
        rates = read_rates(out, side)
        (out / "complete").write_text(
            datetime.datetime.now(datetime.UTC).isoformat() + "\n"
        )
        return rates


def positive(value):
    return isinstance(value, Decimal) and math.isfinite(value) and float(value) > 0


def read_rates(out, side):
    check_conditions(read_json(out / "bench-conditions.json"), side)
    rows = read_json(out / "bench.json")
    if not isinstance(rows, list) or sorted(r["metric"] for r in rows) != sorted(METRICS):
        raise ValueError(f"{side}: expected exactly the two llama.cpp GPU metrics")
    rates = {}
    for row in rows:
        name, value = row["metric"], row["value"]
        if (
            row["reason"] is not None
            or row["set"] != "bench-4"
            or row["category"] != "AI"
            or row["version"] != VERSION
            or row["unit"] != "tokens/s"
            or row["higher_is_better"] is not True
            or row.get("api") != API[side]
            or not positive(value)
        ):
            raise ValueError(
                f"{side}: invalid {name} ({row['reason'] or 'check metric, backend and rate'})"
            )
        rates[name] = value
    return rates


def spreads(out):
    """Each metric's llama-bench standard deviation in tokens/s, as json wrote it."""
    rows = read_json(out / "gpu/bench.json")
    return {r["metric"]: float(r["spread"]) if r.get("spread") is not None else None for r in rows}


def identity(folder):
    pair, source, revision = (
        (folder / key).read_text().strip() for key in ("pair", "source", "maclab")
    )
    if not pair or not source or revision != maclab.COMMIT:
        raise ValueError(f"missing pair/source or wrong Mac Lab revision in {folder}")
    return pair, source


def provenance(folder, side):
    out = folder / "gpu"
    info = read_json(out / "gpu.json")
    if (
        not isinstance(info, dict)
        or info.get("chip") != CHIP
        or str(info.get("source", "")) != (folder / "source").read_text().strip()
        or info.get("maclab") != maclab.COMMIT
        or info.get("api") != API[side]
        or info.get("workload", {}).get("llama_cpp") != VERSION
        or info.get("workload", {}).get("model", {}).get("sha256") != MODEL_SHA256
        or info.get("bench_sha256") != digest(out / "bench.json")
    ):
        raise ValueError(f"expected a matching M5 Max {API[side]} capture in {folder}")
    if side == "omarchy":
        if (
            not re.fullmatch(r"[\w.+-]+", str(info.get("kernel", "")))
            or info.get("reopened") is not True
            or not is_max(info.get("vulkan") or {})
            or valid_trace(info.get("trace")) is None
        ):
            raise ValueError("expected a reopened M5 Max G17C Vulkan device and a full offload")
    elif info.get("os") != MACOS["os"] or info.get("hw_model") != MACOS["hw_model"]:
        raise ValueError("expected the macOS 27.2.1 M5 Max capture")
    return info


def replay(folder):
    out = folder / "gpu"
    if not (out / "complete").is_file():
        raise ValueError(f"incomplete capture: {out}")
    return read_rates(out, folder.name)


def grade(mac, linux):
    # Compare the product of the two ratios, without rounding them or the
    # geometric mean. In particular, equality passes.
    product = math.prod(Fraction(linux[k]) / Fraction(mac[k]) for k in METRICS)
    passed = product >= (Fraction(TARGET) / 100) ** len(METRICS)
    score = 100 * (Decimal(product.numerator) / Decimal(product.denominator)).sqrt()
    return passed, score


def receipt(base):
    mac, linux = base / "macos", base / "omarchy"
    key = identity(mac)
    if identity(linux) != key:
        raise ValueError("macOS and Omarchy pair or source mismatch")
    mac_info, linux_info = provenance(mac, "macos"), provenance(linux, "omarchy")
    if mac_info["workload"] != linux_info["workload"]:
        raise ValueError("macOS and Omarchy staged different llama.cpp workloads")
    reference, measured = replay(mac), replay(linux)
    passed, score = grade(reference, measured)

    def rates(folder, side, values):
        return {
            "api": API[side],
            "tokens_per_s": {k: float(v) for k, v in values.items()},
            "spread": spreads(folder),
            "bench_sha256": digest(folder / "gpu/bench.json"),
        }

    return {
        "schema": SCHEMA,
        "chip": CHIP,
        "category": "GPU Compute AI",
        "pair": key[0],
        "source": key[1],
        "maclab": maclab.COMMIT,
        "workload": linux_info["workload"],
        "macos": {
            **rates(mac, "macos", reference),
            "os": mac_info["os"],
            "hw_model": mac_info["hw_model"],
            "trace": mac_info.get("trace"),
        },
        "omarchy": {
            **rates(linux, "omarchy", measured),
            "kernel": linux_info["kernel"],
            "mesa-aurora": linux_info.get("mesa-aurora"),
            "vulkan-aurora": linux_info.get("vulkan-aurora"),
            "vulkan": linux_info["vulkan"],
            "trace": linux_info["trace"],
            "reopened": True,
            "temp_c_before": linux_info.get("temp_c_before"),
            "temp_c_after": linux_info.get("temp_c_after"),
            "displays": linux_info.get("displays"),
        },
        "ratios_percent": {
            k: float(100 * Fraction(measured[k]) / Fraction(reference[k])) for k in METRICS
        },
        "gpu_compute_ai_percent": float(score),
        "m4_target_percent": float(TARGET),
        "passed": passed,
    }


def summarize(result):
    for k in METRICS:
        a, b = result["macos"]["tokens_per_s"][k], result["omarchy"]["tokens_per_s"][k]
        print(
            f"{LABELS[k]} (tokens/s): macOS={a} Omarchy={b} "
            f"({result['ratios_percent'][k]:.4f}%)",
            file=sys.stderr,
        )
    score, passed = result["gpu_compute_ai_percent"], result["passed"]
    display = f"{score:.6f}" if passed or round(score, 6) < float(TARGET) else str(score)
    print(
        f"{'PASS' if passed else 'FAIL'} GPU Compute AI: M5 Max={display}%, "
        f"target={TARGET}%",
        file=sys.stderr,
    )


def main(argv=None):
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("action", choices=("macos", "omarchy", "score"))
    parser.add_argument("base", type=Path, help="private runbook BASE directory")
    args = parser.parse_args(argv)
    base = args.base.resolve()
    try:
        key = identity(base / "macos")
        if args.action == "macos":
            for metric, value in capture(base, "macos").items():
                print(metric, value, "tokens/s")
            return 0
        if identity(base / "omarchy") != key:
            raise ValueError("macOS and Omarchy pair or source mismatch")
        if args.action == "omarchy":
            capture(base, "omarchy")
        result = receipt(base)
        print(json.dumps(plain(result), allow_nan=False, indent=2))
        summarize(result)
        return 0 if result["passed"] else 1
    except (
        OSError,
        KeyError,
        TypeError,
        ValueError,
        DecimalException,
        subprocess.SubprocessError,
    ) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    signal.signal(signal.SIGTERM, signal.default_int_handler)
    raise SystemExit(main())
