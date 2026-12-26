#!/usr/bin/env python3
# Copyright © 2026 Joshua Warren / mlx-omarchy contributors.
# SPDX-License-Identifier: MIT
"""Matched Vulkan speedup metrics for a speedup pull request.

A merged speedup PR needs matched before/after numbers with logged
commands: the same hardware, kernel, driver, governor and environment on
both sides, both source commits pinned, equal outputs, and a fresh
interleaved run so machine drift lands on both sides. A leg measures one
build on the Vulkan GPU and logs one JSON record per workload that carries
everything a reader needs to judge the number. `compare` turns the legs of
the two sides into a verdict, or refuses with both sides printed when the
pair is not matched.

Leg (one side, one build, one process):

    python3 scripts/bench_vulkan_speedup.py leg --side before \\
        --expect-stamp 0535e62 --seq 0 --pair 0 --out legs.ndjson

A/B (two builds, interleaved; holds the GPU lock for the whole run):

    python3 scripts/bench_vulkan_speedup.py ab \\
        --before-python /venvs/before/bin/python --before-stamp 0535e62 \\
        --after-python /venvs/after/bin/python --after-stamp 1e7cb4b \\
        --pairs 5 --out matched.ndjson

Verdict from an existing leg log:

    python3 scripts/bench_vulkan_speedup.py compare --legs legs.ndjson

The verdict needs at least three legs per side, and the driver runs five
pairs by default. The overall verdict rests on warm_ms of every workload.
The profiler's dispatch, submit and join counts per repetition are exact
and get a verdict of their own (counts_overall): a count that drops while
the time does not move is a count change, not a speedup. The host's graph
and enqueue costs, the cold start and the profiler's GPU ms carry a ratio
and no verdict. The noise band is each side's full range, or
--noise-floor-pct of its median, whichever is larger. Measured by
simulation at 1 to 2 percent spread over four workloads: with five legs a
side about 1 verdict in 500 on unchanged code is other than no-change,
with three legs about 1 in 10, and a real 5 percent gain still reads as a
speedup 98 times in 100.

Per workload a leg separates cold start (the first eval: shader and
pipeline work), warm steady state (the median of --repeats samples after
--warmup), and the host's cost of building the lazy graph and of
enqueueing it. A sample is `fn(); mx.eval(output); mx.synchronize()`:
MLX is lazy, so a sample that stopped at either fn() or synchronize()
would measure graph construction and none of the kernel. `--profile`
adds a second pass in a child process under MLX_OMARCHY_GPU_PROFILE with
dispatch, submit and join counts per repetition and the per-kernel GPU
timestamp shares. The
profiler inserts a barrier per dispatch, so those GPU times are relative
shares and the counts are exact.

Records use schema "vulkan-speedup/1", one JSON object per line. The first
line is the provenance record. Each workload record carries the commit
stamp of the loaded build beside its pin, the provenance verdict, the
command, the environment pins, a keyed host placeholder, chip, kernel and
governor, the Vulkan device and driver the process opened, the procedure,
the output digest, memory and temperature.

Exit codes: 0 measured, or verdict written; 1 a workload or a leg process
failed; 2 bad invocation, GPU lock never granted, or a host that never
went quiescent; 3 provenance, GPU, driver or capability-simulation refusal
(no number is written); 4 the loaded build is not the pinned commit;
5 the two sides are not a matched pair, or there are too few legs for a
verdict.
"""

import argparse
import errno
import fcntl
import hashlib
import json
import os
import platform
import re
import secrets
import shlex
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

SCHEMA = "vulkan-speedup/1"
TOOL = "scripts/bench_vulkan_speedup.py"
DEFAULT_LOCK = "/tmp/m1-gpu.lock"
SEED = 0

EXIT_OK = 0
EXIT_WORKLOAD = 1
EXIT_ENVIRONMENT = 2
EXIT_REFUSED = 3
EXIT_STAMP = 4
EXIT_UNMATCHED = 5

# Decode- and prefill-shaped work, sized for any Apple Silicon machine.
FULL = {"k": 4096, "n": 4096, "t": 256, "heads": 8, "kv": 512, "dim": 64,
        "group": 64, "gdp_batch": 8}
# --quick: the same kernels at smoke size, for a first run on a machine.
QUICK = {"k": 256, "n": 256, "t": 16, "heads": 2, "kv": 32, "dim": 32,
         "group": 64, "gdp_batch": 2}

# (metric, path in the leg record, role). Every metric is a cost, so a
# lower number is faster. "time" decides the overall verdict. "counts" are
# the profiler's exact dispatch, submit and join counts per repetition:
# judged on their own line, because a count that drops while the time does
# not move is not a speedup. "reported" metrics carry a ratio and no
# verdict: the host's graph and enqueue costs are hundredths of a
# millisecond and their noise is most of their size, cold_ms is one sample
# per leg, and the profiler's GPU ms are relative shares.
METRICS = (
    ("warm_ms", ("warm_ms", "median"), "time"),
    ("graph_ms", ("graph_ms", "median"), "reported"),
    ("host_submit_ms", ("host_submit_ms", "median"), "reported"),
    ("cold_ms", ("cold_ms",), "reported"),
    ("dispatches_per_rep", ("profile", "dispatches_per_rep"), "counts"),
    ("submits_per_rep", ("profile", "submits_per_rep"), "counts"),
    ("joins_per_rep", ("profile", "joins_per_rep"), "counts"),
    ("gpu_ms_per_rep", ("profile", "gpu_ms_per_rep"), "reported"),
)
MIN_LEGS = 3
DEFAULT_PAIRS = 5

# What mx.device_info() says about the Vulkan device the process opened.
DEVICE_INFO_KEYS = ("device_name", "driver", "driver_version", "driver_sha",
                    "api_version", "vendor_id", "device_id", "architecture",
                    "stock_driver_warning")


# ---------------------------------------------------------------------------
# Pins, placeholders and facts about the machine
# ---------------------------------------------------------------------------

def commit_stamp(version):
    """The source-commit short SHA a wheel stamps into mx.__version__, or None.

    Release wheels carry ``0.32.2.dev<timestamp>+<short7>`` and diagnostics
    wheels ``+diag.<short7>``. An upstream ``0.32.2`` carries no commit.
    """
    if not isinstance(version, str) or "+" not in version:
        return None
    local = version.split("+", 1)[1].removeprefix("diag.")
    return local if re.fullmatch(r"[0-9a-f]{7,40}", local) else None


def build_kind(version):
    """'release' or 'diagnostics' for a stamped wheel version, else 'unknown'."""
    local = version.split("+", 1)[1] if isinstance(version, str) and "+" in version else ""
    if local.startswith("diag."):
        return "diagnostics"
    return "release" if commit_stamp(version) else "unknown"


SALT_HIDDEN = "<redacted>"


def host_key(salt, node=None):
    """Keyed placeholder for the host name.

    Two legs compare equal only for the same salt and the same host. The
    salt is what keeps the key from being checked against a list of likely
    host names, so no record carries it: the logged commands show
    --host-salt <redacted> (hide_salt). The A/B driver issues one salt per
    run; a leg without a salt records None and no verdict rests on it.
    """
    if not salt:
        return None
    node = platform.node() if node is None else node
    return hashlib.sha256(f"{salt}\0{node}".encode()).hexdigest()[:16]


def _is_salt_flag(item):
    """--host-salt and every unambiguous prefix of it (--ho, --host-s, ...).

    argparse accepts unambiguous prefixes by default, so a shortened salt
    flag must redact like the exact one; the leg parser also refuses them
    outright (allow_abbrev=False), and a refusal record logs its command.
    """
    name = item.split("=", 1)[0]
    return name.startswith("--") and "host-salt".startswith(name[2:]) and len(name) > 2


def hide_salt(argv):
    """argv as it may be logged: the value after --host-salt withheld.

    The token that follows --host-salt, a --host-salt=value form, and the
    same shapes over an unambiguous prefix of the flag are replaced; no
    other argument is touched.
    """
    logged, next_is_salt = [], False
    for item in argv:
        if next_is_salt:
            # The value's position decides, whatever the value looks like.
            logged.append(SALT_HIDDEN)
            next_is_salt = False
        elif "=" in item and _is_salt_flag(item):
            logged.append(item.split("=", 1)[0] + "=" + SALT_HIDDEN)
        else:
            logged.append(item)
            next_is_salt = _is_salt_flag(item)
    return logged


HOME_PATH = re.compile(r"/(?:home|Users)/[A-Za-z0-9_.-]+")


def withhold_local_paths(text):
    """text with the account name in a home directory withheld.

    /home/<name>/... and /Users/<name>/... become /home/<user>/... and
    /Users/<user>/...: the pattern privacy_check.py blocks. A child's
    traceback or a missing interpreter's path would otherwise put it into
    a record meant to be committed as evidence.
    """
    return HOME_PATH.sub(lambda found: found.group(0).rsplit("/", 1)[0] + "/<user>",
                         text)


def record_line(record):
    """One record as the one JSON line that may leave the process: with no
    account path, whatever put one there."""
    return withhold_local_paths(json.dumps(record, sort_keys=True)) + "\n"


def salt_values(argv):
    """Every argv token in a host salt's position, longest first."""
    values, next_is_salt = [], False
    for item in argv:
        if next_is_salt:
            values.append(item)
            next_is_salt = False
        elif "=" in item and _is_salt_flag(item):
            values.append(item.split("=", 1)[1])
        else:
            next_is_salt = _is_salt_flag(item)
    return sorted((value for value in values if value), key=len, reverse=True)


def withhold_salt_values(text, argv):
    """text with every argv token in a host salt's position withheld."""
    for value in salt_values(argv):
        text = text.replace(value, SALT_HIDDEN)
    return text


class UsageRefused(Exception):
    """A command line a subcommand's parser refuses. The message carries no
    salt."""


class _RefusingParser(argparse.ArgumentParser):
    """A subcommand's parser.

    No flag prefix is bound, and a usage error raises UsageRefused instead
    of printing argparse's text, which repeats the offending arguments: an
    unknown or shortened salt flag would print the salt in clear.
    """

    def __init__(self, argv, **kwargs):
        super().__init__(**kwargs)
        self._argv = list(argv)

    def error(self, message):
        raise UsageRefused(withhold_salt_values(message, self._argv))


def leg_failure_text(caught):
    """A failed leg's error without its command line.

    str() of a TimeoutExpired repeats the whole command, salt included.
    """
    if isinstance(caught, subprocess.TimeoutExpired):
        return f"timed out after {caught.timeout} seconds"
    return str(caught)


def caps_sim_refusal(environ=None):
    """(profile, message) under MLX_OMARCHY_CAPS_SIM, else None.

    A simulated run is a dispatch instrument and never a source of
    benchmark evidence (docs/new-chip-bringup.md).
    """
    env = os.environ if environ is None else environ
    profile = env.get("MLX_OMARCHY_CAPS_SIM", "")
    if not profile.strip():
        return None
    return profile, (
        f"MLX_OMARCHY_CAPS_SIM='{profile}' is set. Capability simulation "
        f"never produces speedup metrics; unset it to measure the GPU.")


def env_pins(environ=None):
    """Every MLX_* and VK_* variable of the leg, sorted, plus the recorded
    absence of the simulation switch. A kernel-selection flag set on one
    side only makes the pair unmatched."""
    env = os.environ if environ is None else environ
    pins = {key: env[key] for key in sorted(env)
            if key.startswith(("MLX_", "VK_"))}
    pins["MLX_OMARCHY_CAPS_SIM"] = env.get("MLX_OMARCHY_CAPS_SIM", "")
    return pins


def _read_text(path):
    try:
        return Path(path).read_text(encoding="utf-8").strip()
    except OSError:
        return None


def dt_compatible():
    """The device-tree compatible list, most specific first, or None."""
    for path in ("/proc/device-tree/compatible",
                 "/sys/firmware/devicetree/base/compatible"):
        raw = _read_text(path)
        if raw:
            return [token for token in raw.split("\x00") if token]
    return None


def chip_id(compatible=None, machine=None):
    """The SoC model: the first apple,<model> token (the most specific one:
    j314c is the M1 Max, j293 the base M1), else the machine type."""
    compatible = dt_compatible() if compatible is None else compatible
    apple = [token for token in compatible or [] if token.startswith("apple,")]
    if apple:
        return apple[0].split(",", 1)[1]
    return machine if machine is not None else platform.machine()


def cpu_governor():
    return _read_text("/sys/devices/system/cpu/cpu0/cpufreq/scaling_governor")


def power_source(root="/sys/class/power_supply"):
    try:
        supplies = sorted(os.listdir(root))
    except OSError:
        return None
    kinds = []
    for name in supplies:
        kind = _read_text(os.path.join(root, name, "type"))
        if kind == "Mains" and _read_text(os.path.join(root, name, "online")) == "1":
            return "ac"
        if kind:
            kinds.append(kind.lower())
    return "battery" if "battery" in kinds else None


def boot_id():
    """The kernel's random per-boot id (Linux), or None."""
    return _read_text("/proc/sys/kernel/random/boot_id")


def machine_facts():
    """The facts a matched pair must share: chip, OS, kernel, governor,
    power source and the boot. Within one boot a measurement repeats far
    more tightly than across boots on the same kernel, so an A/B that
    straddles a boot compares two machines."""
    compatible = dt_compatible()
    return {"chip": chip_id(compatible), "compatible": compatible,
            "os": platform.system(), "kernel": platform.release(),
            "governor": cpu_governor(), "power_source": power_source(),
            "boot_id": boot_id()}


def vulkan_identity(mx):
    """The Vulkan device and driver this process opened, from mx.device_info().

    mx.device_info() names the device the work runs on. `vulkaninfo` from a
    shell can list a different one, so it is not consulted.
    """
    info = None
    fn = getattr(mx, "device_info", None)
    if fn is not None:
        try:
            info = fn()
        except Exception:
            info = None
    if not isinstance(info, dict) or not info.get("device_name"):
        return {"available": False, "source": "mx.device_info()",
                "reason": "the loaded mlx reports no device_info()"}
    out = {"available": True, "source": "mx.device_info()"}
    out.update({key: info[key] for key in DEVICE_INFO_KEYS if key in info})
    return out


HWMON_PREFERENCE = ("soc", "gpu", "die", "package", "core", "cpu")


def read_temperature(root="/sys/class/hwmon"):
    """(degrees C, sensor) from hwmon, preferring the SoC or GPU sensor."""
    try:
        names = sorted(os.listdir(root))
    except OSError:
        return None, "no hwmon directory"
    best = None
    for name in names:
        label = _read_text(os.path.join(root, name, "name")) or name
        value = _read_text(os.path.join(root, name, "temp1_input"))
        if value is None or not value.lstrip("-").isdigit():
            continue
        rank = next((i for i, key in enumerate(HWMON_PREFERENCE)
                     if key in label.lower()), len(HWMON_PREFERENCE))
        if best is None or rank < best[0]:
            best = (rank, int(value) / 1000.0, f"hwmon:{label}")
    return (best[1], best[2]) if best else (None, "no hwmon temperature sensor")


def load_facts():
    """One-minute load average and CPU pressure; None where not reported."""
    out = {"loadavg": None, "cpu_psi_avg10": None}
    try:
        out["loadavg"] = round(os.getloadavg()[0], 3)
    except OSError:
        pass
    psi = _read_text("/proc/pressure/cpu")
    if psi:
        found = re.search(r"some avg10=([0-9.]+)", psi)
        if found:
            out["cpu_psi_avg10"] = float(found.group(1))
    return out


def wait_quiescent(max_load=0.5, max_psi=0.0, timeout=300.0, poll=5.0,
                   clock=None, sleep=None):
    """Block until other work on the host has stopped; the last observation,
    or None when the host never went quiet before the timeout."""
    clock = time.monotonic if clock is None else clock
    sleep = time.sleep if sleep is None else sleep
    deadline = clock() + timeout
    while True:
        facts = load_facts()
        load, psi = facts["loadavg"], facts["cpu_psi_avg10"]
        if load is None:
            # A host that reports no load cannot be shown quiet.
            return None
        # A kernel without pressure-stall info reports no PSI; the load
        # average alone then carries the observation, and the record says so.
        if load < max_load and (psi is None or psi <= max_psi):
            return facts
        if clock() >= deadline:
            return None
        sleep(poll)


def tool_identity():
    """The harness beside the wheel: the script's own digest."""
    return {"script": TOOL,
            "sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}


# ---------------------------------------------------------------------------
# Workloads and measurement
# ---------------------------------------------------------------------------

def realize_inputs(mx, *arrays):
    """Evaluate the inputs and wait for them: mx.eval only submits, so a
    clock started right after it would still contain their kernels."""
    mx.eval(*arrays)
    mx.synchronize()


def _make_gemv(mx, d):
    """Decode-shaped dense GEMV: x[1, K] @ W[K, N].

    Every builder realizes its inputs before it returns, so the first
    clock starts on materialized arrays: the cold start is the kernel's
    shader and pipeline work, not the making of the random numbers."""
    x = mx.random.normal((1, d["k"])).astype(mx.float16)
    w = mx.random.normal((d["k"], d["n"])).astype(mx.float16)
    realize_inputs(mx, x, w)
    return lambda: mx.matmul(x, w)


def _make_gemm(mx, d):
    """Prefill-shaped GEMM: X[T, K] @ W[K, N]."""
    x = mx.random.normal((d["t"], d["k"])).astype(mx.float16)
    w = mx.random.normal((d["k"], d["n"])).astype(mx.float16)
    realize_inputs(mx, x, w)
    return lambda: mx.matmul(x, w)


def _make_qgemv(mx, d):
    """Decode-shaped 4-bit affine GEMV. The weight is stored (N, K) and
    transposed at multiply time, as mlx-lm stores and multiplies it."""
    x = mx.random.normal((1, d["k"])).astype(mx.float16)
    w = mx.random.normal((d["n"], d["k"])).astype(mx.float16)
    w_q, scales, biases = mx.quantize(w, group_size=d["group"], bits=4)
    realize_inputs(mx, x, w_q, scales, biases)
    return lambda: mx.quantized_matmul(x, w_q, scales, biases, transpose=True,
                                       group_size=d["group"], bits=4,
                                       mode="affine")


def _make_sdpa(mx, d):
    """Decode-shaped attention: one query against a KV cache."""
    q = mx.random.normal((1, d["heads"], 1, d["dim"])).astype(mx.float16)
    k = mx.random.normal((1, d["heads"], d["kv"], d["dim"])).astype(mx.float16)
    v = mx.random.normal((1, d["heads"], d["kv"], d["dim"])).astype(mx.float16)
    realize_inputs(mx, q, k, v)
    return lambda: mx.fast.scaled_dot_product_attention(
        q, k, v, scale=d["dim"] ** -0.5)


def _gdp_decode_workload(workload_id, *, steps, key_heads, value_heads, key_dim, value_dim):
    """One maskless token per request, including the returned FP32 cache."""
    def make(mx, d):
        b = d["gdp_batch"]
        q = (mx.random.normal((b, 1, key_heads, key_dim)) / key_dim).astype(mx.bfloat16)
        k = (mx.random.normal((b, steps, key_heads, key_dim)) / key_dim**0.5).astype(mx.bfloat16)
        v = mx.random.normal((b, steps, value_heads, value_dim)).astype(mx.bfloat16)
        g = mx.random.uniform(0.9, 1.0, (b, 1, value_heads), dtype=mx.float32)
        beta = mx.random.uniform(0.05, 0.95, (b, steps, value_heads), dtype=mx.float32)
        h0 = mx.random.normal((b, value_heads, value_dim, key_dim), dtype=mx.float32) * 0.1
        realize_inputs(mx, q, k, v, g, beta, h0)

        def forward():
            y, state = mx.fast.gated_delta_update(q, k, v, g, beta, h0)
            # Reinterpret the readout bits without a BF16-to-float conversion.
            return mx.view(y, mx.uint16), state

        return forward

    return {
        "id": workload_id, "op": "gated_delta_update", "make": make,
        "dims": ("gdp_batch",), "opt_in": True,
        "fixed": {"dtype": "bfloat16", "state_dtype": "float32", "tokens": 1,
                  "steps": steps, "key_heads": key_heads, "value_heads": value_heads,
                  "key_dim": key_dim, "value_dim": value_dim},
    }


WORKLOADS = (
    {"id": "gemv-dense", "op": "matmul", "make": _make_gemv, "dims": ("k", "n")},
    {"id": "gemm-prefill", "op": "matmul", "make": _make_gemm, "dims": ("t", "k", "n")},
    {"id": "qgemv-4bit", "op": "quantized_matmul", "make": _make_qgemv,
     "dims": ("k", "n", "group"), "fixed": {"bits": 4, "mode": "affine",
                                            "weight_layout": "(n, k), transpose=True"}},
    {"id": "sdpa-decode", "op": "scaled_dot_product_attention", "make": _make_sdpa,
     "dims": ("heads", "kv", "dim")},
    _gdp_decode_workload("gdp-decode-r1", steps=1, key_heads=24, value_heads=24,
                         key_dim=128, value_dim=64),
    _gdp_decode_workload("gdp-decode-r3", steps=3, key_heads=96, value_heads=96,
                         key_dim=64, value_dim=32),
)


def _make_qgeglu_clip(mx, _dims):
    """Gemma-style clipped GELU over two affine-Q4 BF16 decode projections."""
    from mlx.nn import gelu_approx

    k, n = 2560, 10240
    x = mx.random.normal((1, 1, k)).astype(mx.bfloat16)

    def weight():
        q, s, b = mx.quantize(mx.random.normal((n, k)) * 0.05, group_size=64, bits=4)
        return q, s.astype(mx.bfloat16), b.astype(mx.bfloat16)

    gate, up = weight(), weight()
    realize_inputs(mx, x, *gate, *up)

    def forward():
        g = mx.quantized_matmul(x, *gate, transpose=True, group_size=64, bits=4)
        u = mx.quantized_matmul(x, *up, transpose=True, group_size=64, bits=4)
        return mx.view(gelu_approx(g) * u, mx.uint16)

    return forward


GEGLU_WORKLOAD = {
    "id": "qgeglu-clip", "op": "quantized_matmul+gelu_approx", "make": _make_qgeglu_clip,
    "dims": (), "fixed": {"k": 2560, "n": 10240, "group": 64, "bits": 4,
                          "mode": "affine", "dtype": "bfloat16",
                          "activation": "clipped-tanh-gelu"},
}


def find_workload(workload_id):
    workloads = (*WORKLOADS, GEGLU_WORKLOAD)
    for workload in workloads:
        if workload["id"] == workload_id:
            return workload
    raise SystemExit(f"bench_vulkan_speedup: no workload '{workload_id}'; "
                     f"choose from {[w['id'] for w in workloads]}")


def workload_spec(workload, dims, seed=SEED):
    """Everything two legs must agree on to be the same work."""
    spec = {"id": workload["id"], "op": workload["op"], "dtype": "float16",
            "seed": seed}
    spec.update({key: dims[key] for key in workload["dims"]})
    spec.update(workload.get("fixed", {}))
    return spec


def summary(seconds):
    """Median, min, max and MAD of samples in ms; the samples ride along."""
    if not seconds:
        return {"n": 0, "median": None, "min": None, "max": None, "mad": None,
                "samples": []}
    median = statistics.median(seconds)
    return {"n": len(seconds), "median": round(1000 * median, 4),
            "min": round(1000 * min(seconds), 4),
            "max": round(1000 * max(seconds), 4),
            "mad": round(1000 * statistics.median(
                [abs(s - median) for s in seconds]), 4),
            "samples": [round(1000 * s, 4) for s in seconds]}


def _array_bytes(array):
    """The array's raw bytes. An mlx array has no tobytes(); it exposes the
    buffer protocol, so memoryview reads it. numpy is the last resort."""
    tobytes = getattr(array, "tobytes", None)
    if tobytes is not None:
        return bytes(tobytes())
    try:
        return memoryview(array).tobytes()
    except TypeError:
        pass
    import numpy
    return numpy.asarray(array).tobytes()


def array_digest(arrays):
    """SHA-256 over each output's shape and bytes. Identity is decided on the
    values the device produced, never on a decoded or re-encoded form."""
    digest = hashlib.sha256()
    for array in arrays:
        digest.update(json.dumps(list(array.shape)).encode("ascii"))
        digest.update(_array_bytes(array))
    return digest.hexdigest()


def now():
    return time.perf_counter()


def submit(mx, output):
    """mx.eval on the output: submits the result's graph to the device."""
    mx.eval(*(output if isinstance(output, (list, tuple)) else [output]))


def evaluate(mx, output):
    """Run the op and make it happen.

    MLX is lazy: fn() only builds the result, and mx.synchronize() only
    waits for work that was already submitted, so a sample that stopped at
    either measured graph construction and nothing of the kernel. mx.eval
    submits the result's graph; synchronize then waits for the device."""
    submit(mx, output)
    mx.synchronize()


def timed_reps(mx, fn, repeats, clock=None):
    """(samples, graph, enqueue, output).

    A sample runs fn(), mx.eval(output) and mx.synchronize(), so the
    kernel has completed on the device when the clock stops. graph is the
    lazy graph construction (fn alone); enqueue is mx.eval, the host cost
    of submitting the work while the device is still busy.
    """
    clock = now if clock is None else clock
    samples, graph, enqueue, output = [], [], [], None
    for _ in range(repeats):
        t0 = clock()
        output = fn()
        t1 = clock()
        submit(mx, output)
        t2 = clock()
        mx.synchronize()
        t3 = clock()
        samples.append(t3 - t0)
        graph.append(t1 - t0)
        enqueue.append(t2 - t1)
    return samples, graph, enqueue, output


def measure_workload(mx, workload, dims, warmup, repeats, seed=SEED,
                     clock=None):
    """One workload: cold start, warm steady state, the host's graph and
    enqueue costs, and the output digest. A workload the device will not
    run is a named failure, never a timing."""
    clock = now if clock is None else clock
    record = {"status": None, "error": None, "cold_ms": None, "warm_ms": None,
              "graph_ms": None, "host_submit_ms": None, "output_sha256": None}
    try:
        mx.random.seed(seed)
        fn = workload["make"](mx, dims)  # evaluates its inputs before the clock
        t0 = clock()
        evaluate(mx, fn())
        record["cold_ms"] = round(1000 * (clock() - t0), 4)
        for _ in range(warmup):
            evaluate(mx, fn())
        samples, graph, enqueue, output = timed_reps(mx, fn, repeats, clock)
    except Exception as caught:
        record["status"] = "workload-failed"
        record["error"] = str(caught).split("\n")[0][:200]
        return record
    outputs = output if isinstance(output, (list, tuple)) else [output]
    record["warm_ms"] = summary(samples)
    record["graph_ms"] = summary(graph)
    record["host_submit_ms"] = summary(enqueue)
    record["output_sha256"] = array_digest(outputs)
    record["status"] = "measured"
    return record


def memory_use(mx):
    out = {}
    for key, name in (("peak_bytes", "get_peak_memory"),
                      ("active_bytes", "get_active_memory"),
                      ("cache_bytes", "get_cache_memory")):
        fn = getattr(mx, name, None)
        try:
            out[key] = int(fn()) if fn is not None else None
        except Exception:
            out[key] = None
    return out


# ---------------------------------------------------------------------------
# GPU profile pass (MLX_OMARCHY_GPU_PROFILE)
# ---------------------------------------------------------------------------

def is_apple_device(name):
    lowered = (name or "").lower()
    return "apple" in lowered or "honeykrisp" in lowered or "borealis" in lowered


def tick_delta(start, end, valid_bits):
    """end - start in ticks, unwrapped at 2^valid_bits."""
    if end >= start or valid_bits >= 64 or valid_bits == 0:
        return end - start
    modulus = 1 << valid_bits
    delta = (end - start) % modulus
    return delta if delta <= (modulus >> 1) else delta - modulus


def profile_metrics(events, windows):
    """Per-repetition Vulkan counts and GPU time from a profiler stream.

    events: the NDJSON records (meta, kn, s, d, j, ...). windows: one
    [t0, t1] host-clock pair per repetition, as time.monotonic_ns() reads.
    A submission belongs to the window that holds its submit time, the
    same rule tools/analyze_decode_profile.py applies to token windows.
    """
    meta = next((e for e in events if e.get("k") == "meta"), None)
    if meta is None:
        return {"available": False, "reason": "no meta record: this build "
                "has no GPU profiling, so dispatch, submit and join counts "
                "and GPU timestamps were not recorded"}
    if not windows:
        return {"available": False, "reason": "no repetition was windowed"}
    period = meta.get("period_ns") or 0.0
    valid_bits = meta.get("valid_bits") or 64
    names = next((e.get("names") for e in events if e.get("k") == "kn"), None)
    # On Apple devices the gap between consecutive dispatch ends is the
    # dispatch's own span; the t0 timestamp parks on the stream start.
    dt1 = is_apple_device(meta.get("device"))
    subs = {}
    joins = []
    for event in events:
        kind = event.get("k")
        if kind == "s":
            # The submit time belongs to its submission whether the stream
            # wrote the submit record before or after its dispatch records.
            sub = subs.setdefault(event["s"], {"t": None, "d": []})
            sub["t"] = event.get("t")
        elif kind == "d":
            subs.setdefault(event["s"], {"t": None, "d": []})["d"].append(event)
        elif kind == "j" and event.get("t") is not None:
            joins.append(event["t"])

    def window_of(t):
        if t is None:
            return -1
        for i, (start, end) in enumerate(windows):
            if start <= t < end:
                return i
        return -1

    rows = [{"dispatches": 0, "submits": 0, "joins": 0, "gpu_ns": 0.0,
             "kernels": {}} for _ in windows]
    for sub in subs.values():
        w = window_of(sub["t"])
        if w < 0:
            continue
        rows[w]["submits"] += 1
        previous_t1 = None
        for d in sub["d"]:
            rows[w]["dispatches"] += 1
            t0, t1 = d.get("t0"), d.get("t1")
            gpu_ns = 0.0
            if t0 is not None and t1 is not None:
                delta = (tick_delta(previous_t1, t1, valid_bits)
                         if dt1 and previous_t1 is not None
                         else tick_delta(t0, t1, valid_bits))
                if delta >= 0:
                    gpu_ns = delta * period
                previous_t1 = t1
            else:
                previous_t1 = None
            rows[w]["gpu_ns"] += gpu_ns
            enum = d.get("e")
            name = (names[enum] if names and isinstance(enum, int)
                    and 0 <= enum < len(names) else f"e{enum}")
            key = f"{name}|op={d.get('op')}"
            rows[w]["kernels"][key] = rows[w]["kernels"].get(key, 0.0) + gpu_ns
    for t in joins:
        w = window_of(t)
        if w >= 0:
            rows[w]["joins"] += 1
    kernels = {}
    for row in rows:
        for key, value in row["kernels"].items():
            kernels[key] = kernels.get(key, 0.0) + value
    per_rep = lambda key: statistics.median([row[key] for row in rows])
    return {
        "available": True, "reps": len(windows),
        "timing_mode": "dt1" if dt1 else "t1-t0",
        "dispatches_per_rep": per_rep("dispatches"),
        "submits_per_rep": per_rep("submits"),
        "joins_per_rep": per_rep("joins"),
        "gpu_ms_per_rep": round(per_rep("gpu_ns") / 1e6, 4),
        "relative": True,
        "top_kernels_by_gpu_ms": [
            [key, round(value / 1e6, 4)]
            for key, value in sorted(kernels.items(), key=lambda kv: -kv[1])[:10]],
        "note": "the profiler adds a timestamp pair and a barrier per "
                "dispatch: GPU ms are relative shares, the counts are exact",
    }


def profile_pass(workload, dims, warmup, repeats, timeout=1800,
                 runner=None, environ=None):
    """The same workload in a child process under MLX_OMARCHY_GPU_PROFILE.

    The profiler is fixed when the library loads, so the pass cannot share
    the leg's process. The child writes one host-clock window per
    repetition; this function parses the stream it left behind.
    """
    runner = subprocess.run if runner is None else runner
    env = dict(os.environ if environ is None else environ)
    with tempfile.TemporaryDirectory(prefix="vulkan-speedup-") as tmp:
        stream = os.path.join(tmp, "profile.ndjson")
        marks = os.path.join(tmp, "windows.json")
        env["MLX_OMARCHY_GPU_PROFILE"] = stream
        env["MLX_OMARCHY_GPU_PROFILE_LABEL"] = f"vulkan-speedup:{workload['id']}"
        cmd = [sys.executable, str(Path(__file__).resolve()), "_profile-child",
               "--workload", workload["id"], "--repeats", str(repeats),
               "--warmup", str(warmup), "--out", marks,
               "--dims", json.dumps(dims)]
        try:
            proc = runner(cmd, env=env, capture_output=True, text=True,
                          timeout=timeout)
        except subprocess.TimeoutExpired:
            return {"available": False, "reason": "profile child timed out"}
        if proc.returncode != 0:
            tail = ((proc.stderr or "").strip().splitlines() or [""])[-1]
            return {"available": False, "reason": f"profile child exited "
                    f"{proc.returncode}: {tail[:200]}"}
        try:
            windows = json.loads(Path(marks).read_text())["windows"]
        except (OSError, ValueError, KeyError):
            return {"available": False, "reason": "profile child wrote no windows"}
        events = []
        try:
            with open(stream, encoding="utf-8") as handle:
                for line in handle:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        events.append(json.loads(line))
                    except json.JSONDecodeError:
                        continue
        except OSError:
            events = []
    return profile_metrics(events, windows)


def run_profile_child(argv=None):
    """The --profile child: the workload, warm, once per window. The parent
    has already refused everything a leg refuses."""
    ap = argparse.ArgumentParser(prog="bench_vulkan_speedup _profile-child")
    ap.add_argument("--workload", required=True)
    ap.add_argument("--repeats", type=int, required=True)
    ap.add_argument("--warmup", type=int, default=1)
    ap.add_argument("--out", required=True)
    ap.add_argument("--dims", required=True, help="JSON dict of workload sizes")
    args = ap.parse_args(argv)
    refusal = caps_sim_refusal()
    if refusal:
        sys.stderr.write(f"bench_vulkan_speedup: {refusal[1]}\n")
        return EXIT_REFUSED
    import mlx.core as mx

    import bench_linalg
    reason = bench_linalg.gpu_refusal(mx)
    if reason is not None:
        sys.stderr.write(f"bench_vulkan_speedup: {reason}\n")
        return EXIT_REFUSED
    workload = find_workload(args.workload)
    mx.random.seed(SEED)
    fn = workload["make"](mx, json.loads(args.dims))
    for _ in range(args.warmup):
        evaluate(mx, fn())
    windows = []
    for _ in range(args.repeats):
        t0 = time.monotonic_ns()
        evaluate(mx, fn())
        windows.append([t0, time.monotonic_ns()])
    Path(args.out).write_text(json.dumps({"workload": args.workload,
                                          "repeats": args.repeats,
                                          "windows": windows}),
                              encoding="utf-8")
    return EXIT_OK


# ---------------------------------------------------------------------------
# GPU lock, output
# ---------------------------------------------------------------------------

class GpuLock:
    """flock on the host's GPU lock file. Every GPU leg runs under it; the
    A/B driver holds it across both sides so no other GPU work interleaves
    with a pair."""

    def __init__(self, path=DEFAULT_LOCK, wait=2400.0, poll=1.0,
                 clock=None, sleep=None):
        self.path = path
        self.wait = wait
        self.poll = poll
        self.clock = time.monotonic if clock is None else clock
        self.sleep = time.sleep if sleep is None else sleep
        self.handle = None
        self.error = None

    def acquire(self):
        """True with the lock held. False without it: `error` says why the
        file could not be opened or locked, and stays None when another
        holder simply kept it for the whole wait."""
        deadline = self.clock() + self.wait
        self.error = None
        try:
            self.handle = open(self.path, "a", encoding="utf-8")
        except OSError as caught:
            self.error = f"cannot open {self.path}: {caught.strerror or caught}"
            return False
        while True:
            try:
                fcntl.flock(self.handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
                return True
            except OSError as caught:
                if caught.errno not in (errno.EWOULDBLOCK, errno.EAGAIN, errno.EACCES):
                    self.error = f"cannot lock {self.path}: {caught.strerror or caught}"
                    self.handle.close()
                    self.handle = None
                    return False
                if self.clock() >= deadline:
                    self.handle.close()
                    self.handle = None
                    return False
                self.sleep(self.poll)

    def release(self):
        if self.handle is not None:
            fcntl.flock(self.handle, fcntl.LOCK_UN)
            self.handle.close()
            self.handle = None


def emit(record):
    sys.stdout.write(record_line(record))
    sys.stdout.flush()


def write_out(path, records):
    """Rewrite --out from scratch on every path that got past the header, so
    a file from an earlier run never survives as if it were this run's."""
    if not path:
        return
    with open(path, "w", encoding="utf-8") as handle:
        for record in records:
            handle.write(record_line(record))


def _same_file(a, b):
    """True when two command-line paths name one file."""
    if not a or not b:
        return False
    try:
        return os.path.samefile(a, b)
    except OSError:
        # One of them does not exist yet: compare what the names resolve to.
        return os.path.realpath(a) == os.path.realpath(b)


def _holds_leg_records(path):
    """True when a file holds measured legs, whatever the command line says."""
    try:
        return bool(leg_records(Path(path).read_text(encoding="utf-8")))
    except (OSError, UnicodeDecodeError):
        return False


def _lacks_line_break(path):
    """True when a file has content and no line break at its end."""
    try:
        with open(path, "rb") as existing:
            if existing.seek(0, os.SEEK_END) == 0:
                return False
            existing.seek(-1, os.SEEK_END)
            return existing.read(1) != b"\n"
    except OSError:
        return False


def write_refusal(path, record, legs=None):
    """A refusal replaces --out, so a verdict from an earlier run never
    survives there as if it were this one's -- unless --out is the legs log
    the run read or already holds measured legs. A refusal knows only its own
    record, and legs are never dropped for it: there the refusal is appended
    after what the file holds, so the file's newest record is still this run's
    outcome. The test is on the file, not on the flags, so a typo in --legs
    cannot defeat it. If nothing can be written, the record goes to stdout and
    the file is left as it is."""
    if not path:
        return
    if _same_file(path, legs) or _holds_leg_records(path):
        record = dict(record, appended=True)
        try:
            lead = "\n" if _lacks_line_break(path) else ""
            with open(path, "a", encoding="utf-8") as handle:
                handle.write(lead + record_line(record))
        except OSError:
            emit(record)
        return
    try:
        write_out(path, [record])
    except OSError:
        emit(record)


def leg_records(text):
    """The workload records in a leg's stdout or leg log."""
    records = []
    for line in (text or "").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            record = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(record, dict) and record.get("kind") == "vulkan-speedup-leg":
            records.append(record)
    return records


# ---------------------------------------------------------------------------
# leg
# ---------------------------------------------------------------------------

def _add_common(parser):
    parser.add_argument("--workload", action="append", default=[],
                        help=f"one of {[w['id'] for w in WORKLOADS]}; repeatable, default all")
    parser.add_argument("--repeats", type=int, default=20,
                        help="timed samples per workload after --warmup")
    parser.add_argument("--warmup", type=int, default=3,
                        help="untimed evals after the cold start")
    parser.add_argument("--quick", action="store_true",
                        help="smoke sizes: the same kernels, small enough for a first run")
    parser.add_argument("--profile", action="store_true",
                        help="add the MLX_OMARCHY_GPU_PROFILE pass: dispatch, submit and join counts")
    parser.add_argument("--quiesce-timeout", type=float, default=300.0,
                        help="seconds to wait for load1 < 0.5 and CPU PSI avg10 = 0.00")
    parser.add_argument("--out", default=None, help="also write the JSON lines here")


def leg_parser(argv=()):
    ap = _RefusingParser(argv, prog="bench_vulkan_speedup leg", allow_abbrev=False)
    ap.add_argument("--side", choices=("before", "after"), required=True)
    ap.add_argument("--expect-stamp", required=True,
                    help="short SHA of the commit this build was meant to be")
    ap.add_argument("--seq", type=int, default=0, help="position in the A/B schedule")
    ap.add_argument("--pair", type=int, default=0, help="A/B pair index")
    ap.add_argument("--host-salt", default="",
                    help="salt for the keyed host placeholder; the A/B driver issues one per run")
    ap.add_argument("--lock", default=DEFAULT_LOCK, help="GPU lock file")
    ap.add_argument("--lock-wait", type=float, default=2400.0,
                    help="seconds to wait for the GPU lock")
    ap.add_argument("--lock-held", action="store_true",
                    help="the caller holds the GPU lock for this leg")
    _add_common(ap)
    return ap


def refusal_record(common, spec, status, message):
    record = dict(common)
    record.update(workload=spec, status=status, error=message, cold_ms=None,
                  warm_ms=None, graph_ms=None, host_submit_ms=None,
                  output_sha256=None, memory=None, thermal=None, profile=None,
                  load=None)
    return record


def logged_interpreter():
    """The interpreter as a record may name it.

    Inside the checkout it is named from the repository root (.venv/bin/
    python); anywhere else only by its file name, so the record carries no
    local path. The command is then a description, not something to paste.
    """
    executable = Path(sys.executable or "python")
    root = Path(__file__).resolve().parents[1]
    if executable.parent == root or root in executable.parents:
        return executable.relative_to(root).as_posix()
    return executable.name


def _named_value(argv, flag):
    """The value a command line gives a flag, read without the parser."""
    for position, item in enumerate(argv):
        if item == flag and position + 1 < len(argv):
            return argv[position + 1]
        if item.startswith(flag + "="):
            return item.split("=", 1)[1]
    return None


def _named_out(argv):
    """The --out a command line names, read without the parser."""
    return _named_value(argv, "--out")


def run_leg(argv=None):
    raw = list(sys.argv[1:] if argv is None else argv)
    # The logged command is the whole invocation from the repository root,
    # with the host salt withheld (hide_salt). The script is named by its
    # repository path and the interpreter as logged_interpreter names it,
    # so the record carries no local path.
    command_args = hide_salt(["leg"] + raw)
    command = shlex.join([logged_interpreter(), TOOL] + command_args)
    # Before the parser has run, only a --out named on the command line can
    # have a stale record to replace.
    target = {"out": _named_out(raw)}

    def refuse(code, status, message):
        """No number: one refusal record where the numbers would have been,
        so a file from an earlier run never survives as if it were this one."""
        write_refusal(target["out"], {"schema": SCHEMA, "kind": "vulkan-speedup-refusal",
                                      "status": status, "error": message,
                                      "command": command})
        sys.stderr.write(f"bench_vulkan_speedup: {status}: {message}; "
                         f"refusing to emit speedup metrics\n")
        return code

    try:
        parser = leg_parser(raw)
        args = parser.parse_args(raw)
        if args.repeats < 1 or args.warmup < 0:
            parser.error("--repeats must be at least 1 and --warmup at least 0")
        # The workloads are named before any device is touched, so an
        # unknown one is refused here and not after the header is out.
        selected = ([find_workload(workload_id) for workload_id in args.workload]
                    or [w for w in WORKLOADS if not w.get("opt_in")])
    except UsageRefused as caught:
        # A refused command line is a refusal record like any other, with
        # the salt withheld from the message as from the command.
        return refuse(EXIT_ENVIRONMENT, "usage-refused", str(caught))
    except SystemExit as caught:
        # find_workload exits with its message as the code; --help exits 0.
        if caught.code in (0, None):
            raise
        return refuse(EXIT_ENVIRONMENT, "usage-refused", str(caught.code))
    target["out"] = args.out

    refusal = caps_sim_refusal()
    if refusal:
        return refuse(EXIT_REFUSED, "caps-sim-refused", refusal[1])
    profiled = os.environ.get("MLX_OMARCHY_GPU_PROFILE", "")
    if profiled.strip():
        return refuse(EXIT_REFUSED, "profiled-refused",
                      f"MLX_OMARCHY_GPU_PROFILE='{profiled}' is set in this "
                      f"process: the profiler's per-dispatch barrier makes "
                      f"its timings incomparable; pass --profile to profile "
                      f"a child process instead")
    try:
        import mlx.core as mx
    except ImportError as caught:
        return refuse(EXIT_REFUSED, "mlx-refused",
                      f"mlx is not importable ({caught})")
    import mlx_provenance

    system = platform.system()
    resolver = (mlx_provenance.native_provenance if system == "Darwin"
                else mlx_provenance.installed_provenance)
    provenance = resolver()
    header = {"schema": SCHEMA, "kind": "provenance", "command": command,
              "line": mlx_provenance.provenance_line(provenance),
              "verified": provenance.get("verified")}
    emit(header)

    dims = dict(QUICK if args.quick else FULL)
    specs = [workload_spec(w, dims) for w in selected]
    stamp = commit_stamp(getattr(mx, "__version__", None))
    vulkan = vulkan_identity(mx)
    common = {
        "schema": SCHEMA, "kind": "vulkan-speedup-leg", "side": args.side,
        "seq": args.seq, "pair": args.pair, "command": command,
        "stamp": stamp, "expect_stamp": args.expect_stamp,
        "mlx_version": getattr(mx, "__version__", None),
        "build": build_kind(getattr(mx, "__version__", None)),
        "provenance": {
            "verified": provenance.get("verified"),
            "dist": provenance.get("dist"),
            "dist_version": provenance.get("dist_version"),
            "mx_version": provenance.get("mx_version"),
            "mismatch": provenance.get("mismatch"),
            "line": header["line"]},
        "tool": tool_identity(),
        "env_pins": env_pins(),
        "host_key": host_key(args.host_salt),
        "machine": machine_facts(),
        "vulkan": vulkan,
        "procedure": {
            "warmup": args.warmup, "repeats": args.repeats, "quick": args.quick,
            "profile": bool(args.profile), "dims": dims,
            "timing": "fn(); mx.eval(output); mx.synchronize() per sample; "
                      "cold_ms is the first eval alone; graph_ms is fn alone; "
                      "host_submit_ms is mx.eval, the host enqueue cost",
            "quiescent": "load1 < 0.5 before the first workload, and CPU PSI "
                          "avg10 = 0.00 where the kernel reports pressure",
        },
    }

    refusal = None
    if provenance.get("verified") != "match":
        refusal = (EXIT_REFUSED, "provenance-refused",
                   f"provenance {provenance.get('verified')}: "
                   f"{provenance.get('mismatch')}")
    else:
        import bench_linalg
        reason = bench_linalg.gpu_refusal(mx)
        if reason is not None:
            refusal = (EXIT_REFUSED, "gpu-refused", reason)
        elif vulkan.get("stock_driver_warning"):
            refusal = (EXIT_REFUSED, "gpu-refused",
                       ("the stock Vulkan driver is in use (mx.device_info() "
                        "stock_driver_warning); the measurement would not be "
                        "of the Omarchy driver"))
        elif not vulkan.get("available"):
            refusal = (EXIT_REFUSED, "gpu-refused",
                       (f"no Vulkan device identity: {vulkan.get('reason')}; "
                        f"the driver under test cannot be named"))
        elif stamp is None or stamp != args.expect_stamp:
            refusal = (EXIT_STAMP, "stamp-refused",
                       (f"loaded build stamp {stamp} is not the pinned commit "
                        f"{args.expect_stamp} (mx.__version__ "
                        f"{getattr(mx, '__version__', None)}); both sides: "
                        f"this leg {stamp}, pin {args.expect_stamp}"))
    if refusal is not None:
        code, status, message = refusal
        records = [refusal_record(common, spec, status, message) for spec in specs]
        for record in records:
            emit(record)
        write_out(args.out, [header] + records)
        sys.stderr.write(withhold_local_paths(
            f"bench_vulkan_speedup: {status}: {message}; "
            f"refusing to emit speedup metrics\n"))
        return code

    lock = GpuLock(args.lock, args.lock_wait)
    if args.lock_held:
        lock.acquire = lambda: True
        lock.release = lambda: None
    if not lock.acquire():
        return refuse(EXIT_ENVIRONMENT, "lock-refused", lock.error or (
            f"GPU lock {args.lock} was not granted within {args.lock_wait:g}s"))
    try:
        quiet = wait_quiescent(timeout=args.quiesce_timeout)
        if quiet is None:
            return refuse(EXIT_ENVIRONMENT, "busy-refused",
                          "the host never went quiescent (load1 < 0.5, CPU "
                          "PSI avg10 = 0.00) or reports no load; refusing "
                          "to time a machine that is not shown quiet")
        code = EXIT_OK
        records = []
        for workload, spec in zip(selected, specs):
            record = dict(common)
            record.update(workload=spec)
            before_c, sensor = read_temperature()
            record.update(measure_workload(mx, workload, dims, args.warmup,
                                           args.repeats))
            record["memory"] = memory_use(mx)
            record["thermal"] = {"before_c": before_c, "sensor": sensor,
                                 "after_c": read_temperature()[0]}
            record["load"] = quiet
            if args.profile and record["status"] == "measured":
                record["profile"] = profile_pass(workload, dims, args.warmup,
                                                 args.repeats)
            else:
                record["profile"] = None
            if record["status"] != "measured":
                code = EXIT_WORKLOAD
            records.append(record)
            emit(record)
        write_out(args.out, [header] + records)
        return code
    finally:
        lock.release()


# ---------------------------------------------------------------------------
# compare
# ---------------------------------------------------------------------------

def leg_label(leg):
    spec = leg.get("workload") or {}
    return f"{leg.get('side')} seq={leg.get('seq')} {spec.get('id')}"


def get_path(record, path):
    value = record
    for key in path:
        if not isinstance(value, dict):
            return None
        value = value.get(key)
    return value


def interleaved(sides):
    """True when every side with two or more legs has one in the first half
    of the schedule and one in the second. before,before,after,after puts
    each side in one half and is refused; A B B A and A B A B pass."""
    sides = list(sides)
    half = len(sides) / 2
    for side in set(sides):
        where = [i for i, s in enumerate(sides) if s == side]
        if len(where) >= 2 and not where[0] < half <= where[-1]:
            return False
    return True


SHARED_KEYS = ("schema", "tool", "env_pins", "host_key", "machine", "vulkan",
               "procedure", "build")


def check_match(legs, min_legs=MIN_LEGS):
    """Refusals that make a pair unmatched. Empty means a verdict may be
    computed. Every refusal names both sides."""
    before = [leg for leg in legs if leg.get("side") == "before"]
    after = [leg for leg in legs if leg.get("side") == "after"]
    if not before or not after:
        return [f"need legs on both sides: before={len(before)} after={len(after)}"]
    refusals = []
    if min_legs > 1:
        counts = {side: len({leg.get("seq") for leg in group})
                  for side, group in (("before", before), ("after", after))}
        if min(counts.values()) < min_legs:
            refusals.append(
                f"need at least {min_legs} legs per side: before={counts['before']} "
                f"after={counts['after']}; with 3 legs a side about 1 verdict in "
                f"10 on unchanged code is not no-change, with 5 about 1 in 500")
    for leg in legs:
        if leg.get("status") != "measured":
            refusals.append(f"{leg_label(leg)} is {leg.get('status')}: {leg.get('error')}")
        if (leg.get("provenance") or {}).get("verified") != "match":
            refusals.append(f"{leg_label(leg)} provenance is "
                            f"{(leg.get('provenance') or {}).get('verified')}: "
                            f"no number from an unverified build")
        if leg.get("status") == "measured":
            # A measured leg carries what the verdict reads, or it is not one.
            if not isinstance(leg.get("output_sha256"), str) or not leg["output_sha256"]:
                refusals.append(f"{leg_label(leg)} is measured but carries "
                                f"no output digest")
            for metric in ("warm_ms", "host_submit_ms"):
                median = get_path(leg, (metric, "median"))
                if isinstance(median, bool) or not isinstance(median, (int, float)):
                    refusals.append(f"{leg_label(leg)} is measured but carries "
                                    f"no {metric} median")
    # One leg process = one seq; its workload records share it.
    order, seen = {}, set()
    for leg in legs:
        seq, workload_id = leg.get("seq"), (leg.get("workload") or {}).get("id")
        if seq is None:
            refusals.append("legs need distinct positions: a leg has no seq")
            continue
        if (seq, workload_id) in seen:
            refusals.append(f"legs need distinct positions: two legs share "
                            f"seq {seq} for workload {workload_id}")
        seen.add((seq, workload_id))
        if seq in order and order[seq] != leg.get("side"):
            refusals.append(f"legs need distinct positions: two sides share seq {seq}")
        else:
            order[seq] = leg.get("side")
    schedule = [order[seq] for seq in sorted(order)]
    if schedule and not interleaved(schedule):
        letters = {"before": "B", "after": "A"}
        sides = "".join(letters.get(side, "?") for side in schedule)
        refusals.append(f"legs are not interleaved (schedule {sides}, B=before "
                        f"A=after): run the two sides alternately so drift "
                        f"lands on both")

    stamps = {side: sorted({leg.get("stamp") for leg in group}, key=str)
              for side, group in (("before", before), ("after", after))}
    pins = {side: sorted({leg.get("expect_stamp") for leg in group}, key=str)
            for side, group in (("before", before), ("after", after))}
    for side in ("before", "after"):
        if stamps[side] != pins[side] or len(stamps[side]) != 1 or not stamps[side][0]:
            refusals.append(f"{side} legs do not all carry their pinned commit: "
                            f"stamps={stamps[side]} pins={pins[side]}")
    if stamps["before"] == stamps["after"]:
        refusals.append(f"both sides are the same build: before stamp "
                        f"{stamps['before']} after stamp {stamps['after']}; "
                        f"a speedup needs two different commits")

    for key in SHARED_KEYS:
        values = {side: {json.dumps(leg.get(key), sort_keys=True, default=str)
                         for leg in group}
                  for side, group in (("before", before), ("after", after))}
        for side in ("before", "after"):
            if len(values[side]) > 1:
                refusals.append(f"{side} legs disagree on {key}: "
                                f"{sorted(values[side])}")
        if key == "host_key" and values["before"] == {"null"}:
            refusals.append("host identity unverifiable: the legs ran without "
                            "--host-salt, so same-machine cannot be checked")
        if key == "machine":
            boots = {side: sorted({json.dumps((leg.get("machine") or {}).get("boot_id"))
                                   for leg in group})
                     for side, group in (("before", before), ("after", after))}
            if boots["before"] == ['null'] and boots["after"] == ['null']:
                refusals.append("boot identity unverifiable: no boot_id was recorded")
            elif boots["before"] != boots["after"]:
                refusals.append(f"boots differ between sides: before={boots['before']} "
                                f"after={boots['after']}; same-boot control is mandatory")
        if key == "vulkan" and values["before"] == values["after"] \
                and '"available": false' in next(iter(values["before"])):
            refusals.append("Vulkan driver identity unavailable on both sides; "
                            "the driver match cannot be checked")
        if values["before"] != values["after"]:
            refusals.append(f"{key} differs between sides: before="
                            f"{sorted(values['before'])} after={sorted(values['after'])}")

    for workload_id in sorted({(leg.get("workload") or {}).get("id") for leg in legs}):
        group = [leg for leg in legs if (leg.get("workload") or {}).get("id") == workload_id]
        specs = {json.dumps(leg.get("workload"), sort_keys=True) for leg in group}
        if len(specs) != 1:
            refusals.append(f"{workload_id} is not the same work on every leg: {sorted(specs)}")
        digests = {side: sorted({leg.get("output_sha256") for leg in group
                                 if leg["side"] == side}, key=str)
                   for side in ("before", "after")}
        if len(digests["before"]) != 1 or digests["before"] != digests["after"]:
            refusals.append(f"{workload_id} output differs: before={digests['before']} "
                            f"after={digests['after']}; a speedup keeps the output")
    return refusals


def _mad(values):
    median = statistics.median(values)
    return statistics.median([abs(v - median) for v in values])


def spread(values):
    values = list(values)
    median = statistics.median(values)
    return {"median": round(median, 4),
            "range": round(max(values) - min(values), 4),
            "mad": round(_mad(values), 4), "n": len(values)}


def gain_row(metric, higher_is_better, before, after, min_gain_pct, noise_floor_pct):
    """Before and after as one speedup ratio (above 1 is faster), the gain in
    percent, and a verdict that stays 'no-change' inside the noise band.

    The band is each side's full range, or noise_floor_pct of its median,
    whichever is larger. With three to five legs a side the range is the
    safer measure of what the same code does run to run: the median
    deviation of three values is often far too small. Measured by
    simulation at 1 to 2 percent spread over four workloads, this band
    with five legs a side calls about 1 verdict in 500 on unchanged code
    other than no-change, and reads a real 5 percent gain as a speedup
    98 times in 100.
    """
    row = {"metric": metric, "higher_is_better": higher_is_better,
           "before": spread(before), "after": spread(after)}
    b, a = row["before"]["median"], row["after"]["median"]
    if not b or not a:
        row.update(speedup_ratio=None, gain_pct=None, noise_pct=None,
                   verdict="reported", note="a zero median has no ratio")
        return row
    ratio = (a / b) if higher_is_better else (b / a)
    gain = (ratio - 1.0) * 100.0
    band_before = max(row["before"]["range"], abs(b) * noise_floor_pct / 100.0)
    band_after = max(row["after"]["range"], abs(a) * noise_floor_pct / 100.0)
    noise = 100.0 * (band_before / abs(b) + band_after / abs(a))
    row.update(speedup_ratio=round(ratio, 5), gain_pct=round(gain, 3),
               noise_pct=round(noise, 3))
    if abs(gain) <= noise:
        row["verdict"] = "no-change"
    elif gain < 0:
        row["verdict"] = "regression"
    elif gain < min_gain_pct:
        row["verdict"] = "below-min-gain"
    else:
        row["verdict"] = "speedup"
    return row


def overall_of(verdicts):
    """speedup, regression, mixed or no-change over a list of verdicts.
    Reported rows take no part."""
    judged = [verdict for verdict in verdicts if verdict != "reported"]
    if "speedup" in judged and "regression" in judged:
        return "mixed"
    if "speedup" in judged:
        return "speedup"
    if "regression" in judged:
        return "regression"
    return "no-change"


def compare_document(legs, min_gain_pct=0.0, noise_floor_pct=1.0):
    """The verdict over an already matched pair: one row per workload and
    metric with its role, the thermal range of each side, the overall
    verdict over warm_ms, and the verdict over the profile counts."""
    workloads = []
    for workload_id in sorted({leg["workload"]["id"] for leg in legs}):
        group = [leg for leg in legs if leg["workload"]["id"] == workload_id]
        rows = []
        for metric, path, role in METRICS:
            before = [get_path(leg, path) for leg in group if leg["side"] == "before"]
            after = [get_path(leg, path) for leg in group if leg["side"] == "after"]
            if not before or None in before or None in after:
                continue
            row = gain_row(metric, False, before, after, min_gain_pct, noise_floor_pct)
            row["role"] = role
            if role == "reported":
                row["verdict"] = "reported"
            rows.append(row)
        thermal = {side: [(leg.get("thermal") or {}).get("after_c") for leg in group
                          if leg["side"] == side] for side in ("before", "after")}
        workloads.append({"id": workload_id, "spec": group[0]["workload"],
                          "output_sha256": group[0]["output_sha256"],
                          "rows": rows,
                          "temperature_c": {side: [t for t in values if t is not None]
                                            for side, values in thermal.items()}})
    document = {
        "schema": SCHEMA, "kind": "vulkan-speedup-verdict",
        "stamps": {side: sorted({leg["stamp"] for leg in legs if leg["side"] == side})
                   for side in ("before", "after")},
        "legs": {side: len({leg.get("seq") for leg in legs if leg["side"] == side})
                 for side in ("before", "after")},
        "min_gain_pct": min_gain_pct, "noise_floor_pct": noise_floor_pct,
        "metric_direction": "every metric is a cost in ms or a count; lower is faster",
        "judged": {
            "overall": "warm_ms of every workload",
            "counts_overall": "dispatch, submit and join counts per repetition, "
                              "when --profile ran",
            "reported": "graph_ms, host_submit_ms, cold_ms and the profiler's GPU ms "
                        "carry a ratio and no verdict",
        },
        "noise_band": "each side's full range, or noise_floor_pct of its median, "
                      "whichever is larger",
        "false_alarm": "with 5 legs a side about 1 verdict in 500 on unchanged code "
                       "is not no-change; with 3 legs about 1 in 10 to 1 in 20 "
                       "(simulated, 1 to 2 percent spread, four workloads)",
        "workloads": workloads,
    }
    rows = [row for workload in workloads for row in workload["rows"]]
    document["overall"] = overall_of(
        [row["verdict"] for row in rows if row["role"] == "time"])
    counts = [row["verdict"] for row in rows if row["role"] == "counts"]
    document["counts_overall"] = overall_of(counts) if counts else None
    return document


def format_table(document):
    lines = [f"{'workload':<14} {'metric':<18} {'before':>10} {'after':>10} "
             f"{'speedup':>8} {'gain%':>8} {'noise%':>7}  verdict"]
    for workload in document["workloads"]:
        for row in workload["rows"]:
            before = row["before"]["median"]
            after = row["after"]["median"]
            ratio = row["speedup_ratio"]
            gain = row["gain_pct"]
            noise = row["noise_pct"]
            lines.append(
                f"{workload['id']:<14} {row['metric']:<18} {before:>10.4f} {after:>10.4f} "
                f"{ratio if ratio is not None else float('nan'):>8.4f} "
                f"{gain if gain is not None else float('nan'):>8.3f} "
                f"{noise if noise is not None else float('nan'):>7.3f}  {row['verdict']}")
    stamps = document["stamps"]
    counts = document.get("counts_overall")
    legs = min(document["legs"].values())
    lines.append(f"overall: {document['overall']} (warm_ms)"
                 + (f"   counts: {counts}" if counts else "")
                 + f"   before={stamps['before']} after={stamps['after']}"
                 f"   legs per side: {legs}")
    return "\n".join(lines) + "\n"


def finish_comparison(records, out, min_gain_pct, noise_floor_pct,
                      min_legs=MIN_LEGS):
    """check_match, then either a verdict or a refusal record; never both."""
    legs = [record for record in records
            if record.get("kind") == "vulkan-speedup-leg"]
    refusals = check_match(legs, min_legs)
    if refusals:
        verdict = {"schema": SCHEMA, "kind": "vulkan-speedup-verdict",
                   "overall": "refused", "refusals": refusals}
        write_out(out, records + [verdict])
        for refusal in refusals:
            sys.stderr.write(withhold_local_paths(
                f"bench_vulkan_speedup: REFUSED {refusal}\n"))
        return EXIT_UNMATCHED
    document = compare_document(legs, min_gain_pct, noise_floor_pct)
    write_out(out, records + [document])
    sys.stdout.write(format_table(document))
    sys.stdout.flush()
    return EXIT_OK


def compare_parser(argv=()):
    ap = _RefusingParser(argv, prog="bench_vulkan_speedup compare", allow_abbrev=False)
    ap.add_argument("--legs", required=True, help="leg log with both sides")
    ap.add_argument("--out", default=None, help="also write the verdict here")
    ap.add_argument("--min-gain-pct", type=float, default=0.0,
                    help="gain a speedup verdict must reach")
    ap.add_argument("--noise-floor-pct", type=float, default=1.0,
                    help="smallest per-side noise band, as a percent of the median; "
                         "within one boot the same measurement repeats far below this, "
                         "and a pair that straddles boots is refused")
    ap.add_argument("--min-legs", type=int, default=MIN_LEGS,
                    help="fewest legs each side needs for a verdict")
    return ap


def run_compare(argv=None):
    raw = list(sys.argv[1:] if argv is None else argv)
    try:
        args = compare_parser(raw).parse_args(raw)
    except UsageRefused as caught:
        message = str(caught)
        # --out may be the legs log itself (`compare --legs run.jsonl --out
        # run.jsonl`): a typo in another flag must not cost the legs.
        write_refusal(_named_out(raw), {
            "schema": SCHEMA, "kind": "vulkan-speedup-refusal",
            "status": "usage-refused", "error": withhold_local_paths(message)},
            _named_value(raw, "--legs"))
        sys.stderr.write(f"bench_vulkan_speedup: usage-refused: "
                         f"{withhold_local_paths(message)}\n")
        return EXIT_ENVIRONMENT
    try:
        text = Path(args.legs).read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError) as caught:
        # A leg log that cannot be read is a refusal record too, so an
        # earlier verdict never survives in --out as if it were this one's.
        message = withhold_local_paths(f"{type(caught).__name__}: {caught}")
        write_refusal(args.out, {"schema": SCHEMA, "kind": "vulkan-speedup-refusal",
                                 "status": "legs-unreadable", "error": message}, args.legs)
        sys.stderr.write(f"bench_vulkan_speedup: legs-unreadable: {message}\n")
        return EXIT_ENVIRONMENT
    records = leg_records(text)
    if not records:
        message = "no vulkan-speedup-leg records in the leg log"
        write_refusal(args.out, {"schema": SCHEMA, "kind": "vulkan-speedup-refusal",
                                 "status": "no-leg-records", "error": message}, args.legs)
        sys.stderr.write(f"bench_vulkan_speedup: no-leg-records: {message}\n")
        return EXIT_ENVIRONMENT
    return finish_comparison(records, args.out, args.min_gain_pct,
                             args.noise_floor_pct, args.min_legs)


# ---------------------------------------------------------------------------
# ab
# ---------------------------------------------------------------------------

def run_leg_process(cmd, env=None, timeout=3600.0):
    return subprocess.run(cmd, env=env, capture_output=True, text=True,
                          timeout=timeout, check=False)


def ab_parser(argv=()):
    ap = _RefusingParser(argv, prog="bench_vulkan_speedup ab", allow_abbrev=False)
    ap.add_argument("--before-python", required=True,
                    help="interpreter with the before wheel installed")
    ap.add_argument("--before-stamp", required=True)
    ap.add_argument("--after-python", required=True,
                    help="interpreter with the after wheel installed")
    ap.add_argument("--after-stamp", required=True)
    ap.add_argument("--pairs", type=int, default=DEFAULT_PAIRS,
                    help="before/after pairs; the order flips every pair. Five "
                         "pairs keep a false verdict on unchanged code near "
                         "1 in 500, three put it near 1 in 10")
    _add_common(ap)
    ap.add_argument("--lock", default=DEFAULT_LOCK, help="GPU lock file")
    ap.add_argument("--lock-wait", type=float, default=2400.0)
    ap.add_argument("--leg-timeout", type=float, default=3600.0)
    ap.add_argument("--min-gain-pct", type=float, default=0.0)
    ap.add_argument("--noise-floor-pct", type=float, default=1.0,
                    help="smallest per-side noise band, as a percent of the median")
    ap.add_argument("--min-legs", type=int, default=MIN_LEGS,
                    help="fewest legs each side needs for a verdict")
    return ap


def run_ab(argv=None):
    raw = list(sys.argv[1:] if argv is None else argv)
    started = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    # Before the parser has run, only a --out named on the command line can
    # have a stale verdict to replace.
    target = {"out": _named_out(raw)}

    def run_header(commands, outcome):
        return {"schema": SCHEMA, "kind": "vulkan-speedup-run",
                "tool": tool_identity(), "started_utc": started,
                "finished_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                "pairs": args.pairs,
                "stamps": {"before": args.before_stamp, "after": args.after_stamp},
                "commands": commands, "env_pins": env_pins(), "outcome": outcome}

    def refuse(status, message, code, records=()):
        """No verdict: the log ends with a refusal record, so an earlier
        run's verdict never survives as if it were this one's. With no leg
        of this run's to write, legs already in --out stay where they are."""
        record = {"schema": SCHEMA, "kind": "vulkan-speedup-refusal",
                  "status": status, "error": withhold_local_paths(message)}
        if records:
            write_out(target["out"], list(records) + [record])
        else:
            write_refusal(target["out"], record)
        sys.stderr.write(withhold_local_paths(
            f"bench_vulkan_speedup: {status}: {message}\n"))
        return code

    try:
        parser = ab_parser(raw)
        args = parser.parse_args(raw)
        if args.pairs < 1 or args.repeats < 1 or args.warmup < 0:
            parser.error("--pairs and --repeats must be at least 1 and --warmup at least 0")
        for workload_id in args.workload:
            find_workload(workload_id)
    except UsageRefused as caught:
        return refuse("usage-refused", str(caught), EXIT_ENVIRONMENT)
    except SystemExit as caught:
        # find_workload exits with its message as the code; --help exits 0.
        if caught.code in (0, None):
            raise
        return refuse("usage-refused", str(caught.code), EXIT_ENVIRONMENT)
    target["out"] = args.out

    if args.before_stamp == args.after_stamp:
        return refuse("stamps-equal",
                      f"FAIL: stamps equal ({args.before_stamp}); not distinct. "
                      f"before stamp {args.before_stamp} after stamp "
                      f"{args.after_stamp}; no leg ran", EXIT_UNMATCHED)
    if args.pairs < args.min_legs:
        return refuse("too-few-pairs",
                      f"--pairs {args.pairs} would give {args.pairs} legs per side, "
                      f"below --min-legs {args.min_legs}: with 3 legs a side about "
                      f"1 verdict in 10 on unchanged code is not no-change, with 5 "
                      f"about 1 in 500; no leg ran", EXIT_UNMATCHED)

    lock = GpuLock(args.lock, args.lock_wait)
    if not lock.acquire():
        return refuse("lock-refused", lock.error or (
            f"GPU lock {args.lock} was not granted within {args.lock_wait:g}s"),
            EXIT_ENVIRONMENT)
    try:
        salt = secrets.token_hex(16)
        sides = (("before", args.before_python, args.before_stamp),
                 ("after", args.after_python, args.after_stamp))
        script = str(Path(__file__).resolve())
        commands, legs = [], []
        seq = 0
        for pair in range(args.pairs):
            for side, python, stamp in (sides if pair % 2 == 0 else sides[::-1]):
                cmd = [python, script, "leg", "--side", side, "--expect-stamp",
                       stamp, "--seq", str(seq), "--pair", str(pair),
                       "--repeats", str(args.repeats), "--warmup", str(args.warmup),
                       "--host-salt", salt, "--lock-held",
                       "--quiesce-timeout", str(args.quiesce_timeout)]
                for workload_id in args.workload:
                    cmd += ["--workload", workload_id]
                if args.quick:
                    cmd.append("--quick")
                if args.profile:
                    cmd.append("--profile")
                # The real command carries the salt and the script's local
                # path; the log has neither. It names the script as the
                # repository does, runnable from the repository root.
                logged = [cmd[0], TOOL] + cmd[2:]
                commands.append({"seq": seq, "side": side,
                                 "command": shlex.join(hide_salt(logged))})
                try:
                    proc = run_leg_process(cmd, timeout=args.leg_timeout)
                except (OSError, subprocess.TimeoutExpired) as caught:
                    # A missing interpreter or a leg that ran past its
                    # timeout is a leg that did not finish, never a verdict.
                    return refuse("leg-failed",
                                  f"{side} leg seq={seq} did not run to the end: "
                                  f"{type(caught).__name__}: {leg_failure_text(caught)}",
                                  EXIT_WORKLOAD,
                                  [run_header(commands, "leg-failed")] + legs)
                if proc.returncode != 0:
                    tail = "\n".join((proc.stderr or "").strip().splitlines()[-3:])
                    return refuse("leg-failed",
                                  f"{side} leg seq={seq} exited {proc.returncode}:\n{tail}",
                                  EXIT_WORKLOAD,
                                  [run_header(commands, "leg-failed")] + legs)
                legs.extend(leg_records(proc.stdout))
                seq += 1
        records = [run_header(commands, "complete")] + legs
        return finish_comparison(records, args.out, args.min_gain_pct,
                                 args.noise_floor_pct, args.min_legs)
    finally:
        lock.release()


# ---------------------------------------------------------------------------
# self-test and entry point
# ---------------------------------------------------------------------------

def self_test():
    """Record rules without mlx or a device. Timings here are meaningless;
    only the verdict and refusal behavior is checked."""
    assert commit_stamp("0.32.2.dev202609040917+0535e62") == "0535e62"
    assert commit_stamp("0.32.2.dev202609040917+diag.0535e62") == "0535e62"
    assert commit_stamp("0.32.2") is None and commit_stamp(None) is None
    assert commit_stamp("0.32.2.dev1+not-a-sha") is None
    assert build_kind("0.32.2.dev1+diag.0535e62") == "diagnostics"
    assert build_kind("0.32.2.dev1+0535e62") == "release"

    assert interleaved(["before", "after"])
    assert interleaved(["before", "after", "after", "before"])
    assert interleaved(["before", "after", "after", "before", "before", "after"])
    assert not interleaved(["before", "before", "after", "after"])

    row = gain_row("warm_ms", False, [10.0, 10.0, 10.0], [8.0, 8.0, 8.0], 0.0, 1.0)
    assert row["verdict"] == "speedup" and abs(row["speedup_ratio"] - 1.25) < 1e-9
    row = gain_row("warm_ms", False, [10.0, 10.0, 10.0], [9.95, 9.95, 9.95], 0.0, 1.0)
    assert row["verdict"] == "no-change"
    # The band is the full range: a 3 percent gain inside a side that moves
    # 6 percent run to run is what the same code does.
    row = gain_row("warm_ms", False, [10.0, 10.0, 10.6], [9.7, 9.7, 9.7], 0.0, 1.0)
    assert row["verdict"] == "no-change" and row["noise_pct"] == 7.0
    row = gain_row("warm_ms", False, [10.0, 10.0], [12.0, 12.0], 0.0, 1.0)
    assert row["verdict"] == "regression"
    row = gain_row("tok_s", True, [10.0, 10.0], [12.0, 12.0], 0.0, 1.0)
    assert row["verdict"] == "speedup" and row["speedup_ratio"] == 1.2
    assert overall_of(["speedup", "reported", "no-change"]) == "speedup"
    assert overall_of(["speedup", "regression"]) == "mixed"
    assert overall_of(["reported"]) == "no-change"

    events = [
        {"k": "meta", "device": "Apple M1 (Honeykrisp)", "period_ns": 1000.0,
         "valid_bits": 64},
        {"k": "kn", "names": ["Matmul", "Qmm"]},
        {"k": "s", "s": 1, "t": 100},
        {"k": "d", "s": 1, "e": 0, "op": "matmul", "t0": 5, "t1": 25},
        {"k": "d", "s": 1, "e": 1, "op": "qmm", "t0": 30, "t1": 60},
        {"k": "j", "t": 150},
        {"k": "s", "s": 2, "t": 1100},
        {"k": "d", "s": 2, "e": 0, "op": "matmul", "t0": 500, "t1": 520},
        {"k": "end"},
    ]
    out = profile_metrics(events, [[90, 200], [1090, 1200], [2000, 2100]])
    assert out["available"] and out["reps"] == 3
    assert out["dispatches_per_rep"] == 1 and out["submits_per_rep"] == 1
    # dt1 on Apple devices: the second dispatch is 60 - 25 = 35 ticks of 1 us,
    # and the third window holds no submission at all.
    assert out["top_kernels_by_gpu_ms"] == [
        ["Matmul|op=matmul", 0.04], ["Qmm|op=qmm", 0.035]]
    assert out["gpu_ms_per_rep"] == 0.02 and out["joins_per_rep"] == 0
    assert out["timing_mode"] == "dt1"
    events[0]["device"] = "llvmpipe"
    out = profile_metrics(events, [[90, 200], [1090, 1200], [2000, 2100]])
    assert out["timing_mode"] == "t1-t0"
    assert out["top_kernels_by_gpu_ms"] == [
        ["Matmul|op=matmul", 0.04], ["Qmm|op=qmm", 0.03]]
    # A timestamp counter that wrapped: 250 -> 3 is 9 ticks at 8 valid bits.
    wrapped = profile_metrics(
        [{"k": "meta", "device": "Apple M1", "period_ns": 1000.0, "valid_bits": 8},
         {"k": "s", "s": 1, "t": 5}, {"k": "d", "s": 1, "e": 0, "op": "x", "t0": 250, "t1": 3}],
        [[0, 10]])
    assert wrapped["gpu_ms_per_rep"] == 0.009
    assert profile_metrics([{"k": "s", "s": 1, "t": 1}], [[0, 2]])["available"] is False

    assert host_key("salt", node="lab-a") == host_key("salt", node="lab-a")
    assert host_key("salt", node="lab-a") != host_key("salt", node="lab-b")
    assert host_key("salt", node="lab-a") != host_key("other", node="lab-a")
    assert host_key("", node="lab-a") is None
    print("bench_vulkan_speedup self-test ok")
    return EXIT_OK


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv and argv[0] == "leg":
        return run_leg(argv[1:])
    if argv and argv[0] == "ab":
        return run_ab(argv[1:])
    if argv and argv[0] == "compare":
        return run_compare(argv[1:])
    if argv and argv[0] == "_profile-child":
        return run_profile_child(argv[1:])
    ap = argparse.ArgumentParser(prog="bench_vulkan_speedup",
                                 description=__doc__.split("\n", 1)[0])
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("command", nargs="?", choices=("leg", "ab", "compare"))
    args = ap.parse_args(argv)
    if args.self_test:
        return self_test()
    ap.print_help()
    return EXIT_ENVIRONMENT


if __name__ == "__main__":
    sys.exit(main())
