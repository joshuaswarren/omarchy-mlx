#!/usr/bin/env python3
"""Streaming memory bandwidth through MLX: GB/s and % of spec, per op and device.

Four streaming shapes run on mx.gpu (and on mx.cpu with --device cpu), each
over buffers far larger than any cache, so every byte comes from or goes to
memory. N is the size of one operand:

  copy   out = src                 read N + write N    = 2N bytes per pass
  triad  out = a + b               read 2N + write N   = 3N bytes per pass
  read   out = sum(src)            read N              =  N bytes per pass
  fill   out = full(shape, 1.0)    write N             =  N bytes per pass

GB/s is bytes moved divided by the median wall time over --passes timed passes
(--warmup untimed passes first). 1 GB is 1e9 bytes. Each pass ends in mx.eval,
so the work is complete when the clock stops. Every op's output is checked
against its expected value before its time is reported (copy: destination
equals source; triad: every element 2.0; read: the sum equals the element
count within 1e-4; fill: every element 1.0), so a skipped or wrong kernel
cannot produce a number. A row whose slowest pass is more than 1.25x its
fastest is marked UNSTABLE and a row that fails its check is marked BAD and
leaves the peak.

The MLX provenance line (scripts/mlx_provenance.py) is printed with the
numbers, and the run exits 3 unless the loaded binaries match the installed
wheel's RECORD (verified=match). --allow-unverified downgrades a source build
(verified=unverified or no-metadata) to a printed warning; a mismatch always
refuses.

The percentage of theoretical spec needs the number for the part that is
running, so the spec is resolved rather than assumed. Apple lists two M5 Max
parts with different bandwidth: the 32-core GPU part is 460 GB/s (36 GB) and
the 40-core GPU part is 614 GB/s (48, 64 or 128 GB) (apple.com/macbook-pro/
specs/, read 2026-12-28). Resolution order: --spec-gbs (an explicit number
wins; a comma list prints a percentage for each), --gpu-cores (table lookup),
the runtime core count (vulkaninfo's activeComputeUnitCount, then the device
tree's apple,core-count), then the memory configuration the spec page ties to
each part, labelled inference. The receipt records the number, the rule that
chose it and the source; a part that resolves to nothing gets no percentage.

The structured receipt (--json, and one "result:" JSON line per op) carries
the measured GB/s, the percentage of theoretical spec, the resolved spec with
its source, the provenance dict and the exact command. Host identity (host
and user names, home paths, dotted-quad addresses) is redacted with the
Redactor from scripts/collect_common.py before the record is written; chip,
model and device names are kept. A quiescence verdict (count of model-server
processes and the 1-minute load, never raw process output) is recorded beside
the numbers, because a desktop in use shares the GPU.

Self-test (no GPU, no mlx needed): python3 bench_memory_bandwidth.py --self-test
proves the byte accounting, the median and spread statistics, the percentage
formatting, the memory refusal and the timed loop itself against a fake array
module with a scripted clock, including that a wrong output is marked BAD and
dropped from the peak. Self-test timings are meaningless; only the arithmetic
and the refusal paths are verified.

Exit codes: 0 measured; 2 bad invocation or unusable environment;
3 provenance refusal; 4 memory refusal (the working set exceeds --max-frac of
physical memory).
"""

import argparse
import contextlib
import json
import math
import os
import platform
import re
import statistics
import sys
import time
from pathlib import Path

GIB = 1 << 30
GB = 1_000_000_000
UNSTABLE_SPREAD = 1.25

# Theoretical memory bandwidth per part, with its source. Every number here is
# quoted from one publisher page so a receipt can name where its percentage's
# denominator came from.
SPEC_SOURCE = {
    "publisher": "Apple",
    "title": "MacBook Pro Tech Specifications",
    "url": "https://www.apple.com/macbook-pro/specs/",
    "retrieved": "2026-12-28",
}
# chip -> parts. gpu_cores None means every configuration of the chip shares
# the figure; memory_gb lists the memory configurations the page sells the
# part with (None when the page does not tie them to the part).
SPEC_TABLE = {
    "M5 Max": [
        {"gpu_cores": 40, "memory_gb": (48, 64, 128), "gbps": 614.0,
         "variant": "40-core GPU"},
        {"gpu_cores": 32, "memory_gb": (36,), "gbps": 460.0,
         "variant": "32-core GPU"},
    ],
    "M5 Pro": [
        {"gpu_cores": None, "memory_gb": None, "gbps": 307.0,
         "variant": "16- or 20-core GPU"},
    ],
}
# Memory a machine reports is below the configuration's name (128 GB reports
# about 122 GiB of MemTotal), so a configuration matches within this fraction.
MEMORY_MATCH_FRACTION = 0.10
# Process names that mark a host as serving; only a count is ever recorded.
SERVING_PROCESS_NAMES = (
    "mlx_lm", "mlx-lm", "mlx_omarchy", "mlx-serve", "mlsx", "omlx", "vllm",
    "llama-server", "llama.cpp", "ollama", "litellm", "text-generation",
    "lmstudio", "sglang", "tensorfold", "sushi", "mcdma",
)
# Record keys that hold chip, model or device names. A host named after a
# model word ("m5") must not redact inside them.
IDENTITY_KEYS = frozenset((
    "model", "chip", "chip_name", "compatible", "deviceName", "device_name",
    "product", "product_name", "machine_model", "variant",
))

# op -> (bytes moved per pass in units of N, what it does)
OPS = {
    "copy": (2, "out = src            read N + write N"),
    "triad": (3, "out = a + b          read 2N + write N"),
    "read": (1, "out = sum(src)       read N"),
    "fill": (1, "out = full(N, 1.0)   write N"),
}
DTYPES = ("float32", "float16", "bfloat16", "uint8")
DTYPE_WIDTH = {"float32": 4, "float16": 2, "bfloat16": 2, "uint8": 1}


class MemoryRefusal(RuntimeError):
    """The working set would not fit under --max-frac of physical memory."""


# ---- pure arithmetic (no mlx) ---------------------------------------------

def op_bytes(op, nbytes):
    """Bytes moved in one pass of `op` over operands of `nbytes` bytes."""
    return OPS[op][0] * nbytes


def resident_bytes(op, nbytes):
    """Bytes of device memory an op needs resident: inputs plus output."""
    return {"copy": 2, "triad": 3, "read": 1, "fill": 1}[op] * nbytes


def leg_resident_bytes(ops, nbytes):
    """Inputs a and b are allocated once and shared by every op in a leg."""
    inputs = 2 * nbytes if "triad" in ops else nbytes
    widest_output = max(resident_bytes(op, nbytes) - inputs for op in ops)
    return inputs + widest_output


def gbps(nbytes_moved, seconds):
    return nbytes_moved / GB / seconds


def stats(seconds):
    """median / min / max wall seconds and spread = max / min."""
    lo, hi = min(seconds), max(seconds)
    return {"median_s": statistics.median(seconds), "min_s": lo, "max_s": hi,
            "spread": hi / lo if lo else math.inf}


def parse_specs(text):
    specs = []
    for token in str(text).replace(";", ",").split(","):
        token = token.strip()
        if not token:
            continue
        try:
            value = float(token)
        except ValueError as exc:
            raise ValueError(f"bad --spec-gbs entry {token!r}: not a number") from exc
        if not (value > 0 and math.isfinite(value)):
            raise ValueError(f"bad --spec-gbs entry {token!r}: must be > 0 and finite")
        specs.append(value)
    if not specs:
        raise ValueError("--spec-gbs needs at least one number")
    return specs


def pct_line(gbs_value, specs):
    if not specs:
        return "n/a (no theoretical spec resolved)"
    return "; ".join(f"{100.0 * gbs_value / s:.2f}% of {s:g} GB/s" for s in specs)


# ---- theoretical spec resolution (no mlx) ---------------------------------

# A chip token inside a string that names Apple: the Vulkan deviceName
# ("Apple M5 Max (G17C B1)") or the device-tree model ("Apple MacBook Pro
# (14-inch PROLED XDR, M5 Max, 2026)"), where the chip is not next to "Apple".
CHIP_RE = re.compile(r"\b(M\d)(?: (Ultra|Max|Pro))?\b")
CORES_RE = re.compile(r"activeComputeUnitCount\s*=\s*(\d+)")
DT_CORE_COUNT_GLOBS = (
    "/proc/device-tree/soc*/gpu*/apple,core-count",
    "/proc/device-tree/soc*/sgx*/gpu*/apple,core-count",
    "/proc/device-tree/gpu*/apple,core-count",
)


def chip_name(*texts):
    """'M5 Max' from the first text that names an Apple chip, else None."""
    for text in texts:
        if not text or "apple" not in str(text).lower():
            continue
        m = CHIP_RE.search(str(text))
        if m:
            return m.group(1) + (f" {m.group(2)}" if m.group(2) else "")
    return None


def gpu_cores_from_vulkaninfo_text(text):
    """activeComputeUnitCount from `vulkaninfo` output, else None.

    That field (VK_AMD_shader_core_properties2) is the core count the
    omarchy backend itself reads (overlay/mlx/backend/omarchy/device.cpp).
    """
    m = CORES_RE.search(text or "")
    return int(m.group(1)) if m else None


def device_tree_gpu_cores():
    """apple,core-count of a device-tree GPU node, else None."""
    import glob
    for pattern in DT_CORE_COUNT_GLOBS:
        for path in glob.glob(pattern):
            try:
                raw = Path(path).read_bytes()
            except OSError:
                continue
            if raw:
                return int.from_bytes(raw[: len(raw) - len(raw) % 2 or 1], "big")
    return None


def spec_for(chip, gpu_cores=None, memory_bytes=None):
    """Theoretical spec for the running part, with the rule that chose it.

    Returns a dict for the receipt: gbps (None when unresolved), chip,
    variant, gpu_cores, selection, source and, when unresolved, the reason.
    `selection` names the rule so a reader can judge the denominator:
    "table: chip" (every configuration shares the figure),
    "table: gpu cores" (the runtime reported the count) or
    "table: memory configuration (inference)" (the count was not readable and
    the memory the machine reports matches one configuration the page sells
    the part with).
    """
    out = {"gbps": None, "chip": chip, "variant": None, "gpu_cores": gpu_cores,
           "selection": None, "source": dict(SPEC_SOURCE), "reason": None}
    if not chip:
        out["reason"] = "no Apple chip named by the device tree model or the Vulkan device name"
        return out
    parts = SPEC_TABLE.get(chip)
    if not parts:
        out["reason"] = (f"no spec table entry for {chip}; pass --spec-gbs with the "
                         f"part's published memory bandwidth")
        return out
    if gpu_cores is not None:
        for part in parts:
            if part["gpu_cores"] == gpu_cores:
                out.update(gbps=part["gbps"], variant=part["variant"],
                           selection="table: gpu cores")
                return out
    for part in parts:
        if part["gpu_cores"] is None and len(parts) == 1:
            out.update(gbps=part["gbps"], variant=part["variant"], selection="table: chip")
            return out
    if memory_bytes:
        gib = memory_bytes / GIB
        best, best_gap = None, None
        for part in parts:
            for config_gb in part["memory_gb"] or ():
                gap = abs(gib - config_gb) / config_gb
                if best_gap is None or gap < best_gap:
                    best, best_gap = part, gap
        if best is not None and best_gap <= MEMORY_MATCH_FRACTION:
            out.update(gbps=best["gbps"], variant=best["variant"],
                       selection="table: memory configuration (inference)",
                       memory_gib=round(gib, 1))
            return out
    listed = "; ".join(
        f"{p['variant']}: {p['gbps']:g} GB/s" + (
            f" ({', '.join(str(g) for g in p['memory_gb'])} GB)" if p["memory_gb"] else "")
        for p in parts)
    out["reason"] = (f"{chip} has more than one part ({listed}); the GPU core count "
                     f"was not readable and "
                     + (f"{memory_bytes / GIB:.1f} GiB matches no configuration; "
                        if memory_bytes else "the memory size is unknown; ")
                     + "pass --gpu-cores or --spec-gbs")
    return out


def resolve_spec(args_spec_gbs, args_gpu_cores, model, device_name, vulkaninfo_text,
                 memory_bytes):
    """(specs list for the percentage lines, theoretical dict for the receipt)."""
    chip = chip_name(model, device_name)
    if args_spec_gbs is not None:
        specs = parse_specs(args_spec_gbs)
        theoretical = {"gbps": specs[0] if len(specs) == 1 else None, "chip": chip,
                       "variant": None, "gpu_cores": args_gpu_cores,
                       "selection": "cli: --spec-gbs", "source": {"kind": "cli"},
                       "reason": None}
        return specs, theoretical
    cores = (args_gpu_cores if args_gpu_cores is not None
             else gpu_cores_from_vulkaninfo_text(vulkaninfo_text))
    if cores is None:
        cores = device_tree_gpu_cores()
    theoretical = spec_for(chip, cores, memory_bytes)
    if args_gpu_cores is not None and theoretical["gbps"] is not None:
        theoretical["selection"] = "table: gpu cores (--gpu-cores)"
    return ([theoretical["gbps"]] if theoretical["gbps"] else [], theoretical)


# ---- receipt hygiene (no mlx) ---------------------------------------------

def serving_process_count():
    """Number of running processes whose command line names a model server.

    A count only: command lines can carry secrets, so none is kept or printed.
    """
    count = 0
    try:
        entries = list(Path("/proc").iterdir())
    except OSError:
        return None
    for entry in entries:
        if not entry.name.isdigit():
            continue
        try:
            cmdline = (entry / "cmdline").read_bytes().lower()
        except OSError:
            continue
        mine = f"{os.getpid()}".encode()
        if cmdline.startswith(mine) or str(Path(__file__).name).lower().encode() in cmdline:
            continue  # this harness and its own interpreter
        if any(name.lower().encode() in cmdline for name in SERVING_PROCESS_NAMES):
            count += 1
    return count


def quiescence_verdict(loadavg, ncpu, serving_processes):
    """'quiescent' when no model server runs and the 1-minute load is under
    half the CPUs; 'busy' otherwise; 'unknown' when neither could be read."""
    load1 = loadavg[0] if loadavg else None
    if load1 is None and serving_processes is None:
        verdict = "unknown"
    else:
        busy = bool(serving_processes) or (load1 is not None and load1 > 0.5 * max(ncpu, 1))
        verdict = "busy" if busy else "quiescent"
    return {"serving_processes": serving_processes, "loadavg1": load1,
            "cpu_count": ncpu, "verdict": verdict}


def _redact(redactor, value, key=None):
    if isinstance(value, str):
        return redactor.apply(value, field="chip" if key in IDENTITY_KEYS else key)
    if isinstance(value, dict):
        return {k: _redact(redactor, v, k) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_redact(redactor, v, key) for v in value]
    return value


def redact_record(record, redactor=None):
    """(record, info): host identity replaced with placeholders.

    Uses scripts/collect_common.py's Redactor (the repository's redaction
    shape). When it cannot be imported the record is returned unchanged and
    info says so, so an unredacted receipt is never mistaken for a redacted one.
    """
    if redactor is None:
        try:
            sys.path.insert(0, str(Path(__file__).resolve().parent))
            from collect_common import Redactor
        except ImportError as exc:  # the harness may be copied alone to /tmp
            return record, {"applied": False,
                            "reason": f"collect_common.Redactor not importable "
                                      f"({type(exc).__name__})"}
        redactor = Redactor()
    out = _redact(redactor, record)
    return out, {"applied": True, "counts": dict(redactor.counts)}


def ensure_memory(needed, total, max_frac):
    """Raise MemoryRefusal when `needed` exceeds `max_frac` of `total`."""
    if total <= 0:
        return
    if needed > max_frac * total:
        raise MemoryRefusal(
            f"working set {needed / GIB:.2f} GiB exceeds --max-frac "
            f"{max_frac:g} of physical memory {total / GIB:.2f} GiB; "
            f"lower --gib")


def physical_memory_bytes():
    try:
        return os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")
    except (ValueError, OSError, AttributeError):
        return 0


def peak(rows):
    """Highest median GB/s among rows whose check passed."""
    good = [r for r in rows if r["check"] == "ok"]
    return max((r["median_gbs"] for r in good), default=None)


def stability(row):
    return "UNSTABLE" if row["spread"] > UNSTABLE_SPREAD else "stable"


# ---- environment facts (read-only) ----------------------------------------

def hottest_hwmon_temp():
    """(label, degC) of the hottest hwmon sensor on Linux, else None."""
    root = Path("/sys/class/hwmon")
    best = None
    try:
        entries = sorted(root.glob("hwmon*/temp*_input"))
    except OSError:
        return None
    for sensor in entries:
        try:
            millideg = int(sensor.read_text().strip())
        except (OSError, ValueError):
            continue
        label_file = sensor.with_name(sensor.name.replace("_input", "_label"))
        try:
            label = label_file.read_text().strip()
        except OSError:
            label = sensor.parent.name + "/" + sensor.name
        if best is None or millideg > best[1]:
            best = (label, millideg / 1000.0)
    return best


def device_tree_model():
    for path in ("/proc/device-tree/model", "/proc/device-tree/compatible"):
        try:
            return Path(path).read_bytes().split(b"\0")[0].decode(errors="replace").strip()
        except OSError:
            continue
    return None


def vulkan_icds():
    try:
        return sorted(p.name for p in Path("/usr/share/vulkan/icd.d").glob("*.json"))
    except OSError:
        return []


def relevant_env():
    """MLX_/VK_/Metal/MTL_ variables, minus any whose name marks a secret."""
    secret = re.compile(r"(?i)token|secret|passwd|password|api_?key|private_?key")
    return {k: v for k, v in sorted(os.environ.items())
            if k.startswith(("MLX_", "VK_", "Metal", "MTL_")) and not secret.search(k)}


def parse_vulkaninfo_summary(text):
    """Loader-visible Vulkan devices from `vulkaninfo --summary` output.

    One dict per device: a `GPU<n>:` line (--summary) or a
    VkPhysicalDeviceProperties block (full dump). Keeps apiVersion,
    deviceName, driverName (when the driver reports
    VK_KHR_driver_properties) and the driverInfo line.
    """
    devices = []
    current = None
    for line in text.splitlines():
        stripped = line.strip()
        if re.fullmatch(r"GPU\d+:", stripped) or stripped.startswith("VkPhysicalDeviceProperties:"):
            current = {}
            devices.append(current)
            continue
        if current is None:
            continue
        key, sep, value = stripped.partition("=")
        key = key.strip()
        if not sep or key not in ("apiVersion", "deviceName", "driverName", "driverInfo"):
            continue
        if key not in current:
            current[key] = value.strip()
    return devices


def vulkaninfo_summary():
    """Devices the system loader lists, or an error string. Never raises."""
    import subprocess
    try:
        out = subprocess.run(["vulkaninfo", "--summary"], capture_output=True,
                             text=True, timeout=30, check=False)
    except (OSError, subprocess.SubprocessError) as exc:
        return {"error": f"{type(exc).__name__}: {exc}"}
    devices = parse_vulkaninfo_summary(out.stdout)
    if devices:
        return {"devices": devices}
    return {"error": (out.stderr or out.stdout).strip()[-400:] or "no devices listed"}


def vulkaninfo_text(timeout=90):
    """Full `vulkaninfo` output (for activeComputeUnitCount), or None. Never raises."""
    import subprocess
    try:
        out = subprocess.run(["vulkaninfo"], capture_output=True, text=True,
                             timeout=timeout, check=False)
    except (OSError, subprocess.SubprocessError):
        return None
    return out.stdout or None


def environment():
    load = None
    try:
        load = [round(x, 2) for x in os.getloadavg()]
    except OSError:
        pass
    u = platform.uname()
    return {
        # node (the host name) is a placeholder: a receipt records the chip,
        # OS and driver, never the host
        "uname": {"system": u.system, "node": "[host]", "release": u.release,
                  "version": u.version, "machine": u.machine, "processor": u.processor},
        "model": device_tree_model(),
        "physical_memory_gib": physical_memory_bytes() / GIB,
        "vulkan_icds": vulkan_icds(),
        "vulkaninfo": vulkaninfo_summary(),
        "loadavg": load,
        "env": relevant_env(),
    }


# ---- measurement ----------------------------------------------------------

def make_ops(mx):
    return {
        "copy": lambda a, b: mx.copy(a),
        "triad": lambda a, b: a + b,
        "read": lambda a, b: mx.sum(a),
        "fill": lambda a, b: mx.full(a.shape, 1.0, dtype=a.dtype),
    }


def make_checks(mx, n_elements):
    def copy_ok(out, a, b):
        return bool(mx.array_equal(out, a))

    def triad_ok(out, a, b):
        return bool(mx.array_equal(out, mx.full(a.shape, 2.0, dtype=a.dtype)))

    def read_ok(out, a, b):
        return math.isclose(float(out), n_elements, rel_tol=1e-4)

    def fill_ok(out, a, b):
        return bool(mx.array_equal(out, mx.full(a.shape, 1.0, dtype=a.dtype)))

    return {"copy": copy_ok, "triad": triad_ok, "read": read_ok, "fill": fill_ok}


def measure_op(mx, clock, op_fn, check_fn, a, b, warmup, passes):
    """Time `passes` copies of one op after `warmup` untimed passes.

    Returns the wall seconds of every pass and whether the last output passed
    its check. The clock is injected so the self-test can script it.
    """
    for _ in range(warmup):
        mx.eval(op_fn(a, b))
    if hasattr(mx, "synchronize"):
        mx.synchronize()
    seconds = []
    out = None
    for _ in range(passes):
        t0 = clock()
        out = op_fn(a, b)
        mx.eval(out)
        seconds.append(clock() - t0)
    return seconds, bool(check_fn(out, a, b))


def run_leg(mx, clock, device, ops, gib, dtype, warmup, passes):
    width = DTYPE_WIDTH[dtype]
    n_elements = gib * GIB // width
    nbytes = n_elements * width
    shape = (n_elements,)
    mx.set_default_device(device)
    a = mx.ones(shape, dtype=getattr(mx, dtype))
    b = mx.ones(shape, dtype=getattr(mx, dtype))
    mx.eval(a, b)
    op_fns, checks = make_ops(mx), make_checks(mx, n_elements)
    rows = []
    for op in ops:
        seconds, ok = measure_op(mx, clock, op_fns[op], checks[op], a, b, warmup, passes)
        s = stats(seconds)
        rows.append({
            "op": op,
            "bytes_per_pass": op_bytes(op, nbytes),
            "median_gbs": gbps(op_bytes(op, nbytes), s["median_s"]),
            "min_gbs": gbps(op_bytes(op, nbytes), s["max_s"]),
            "max_gbs": gbps(op_bytes(op, nbytes), s["min_s"]),
            "spread": s["spread"],
            "check": "ok" if ok else "BAD",
            "seconds": seconds,
        })
    return {"device": device, "gib": gib, "dtype": dtype, "elements": n_elements,
            "bytes_per_operand": nbytes, "rows": rows}


# ---- reporting --------------------------------------------------------------

def format_table(leg, specs):
    head = (f"{'op':<6}{'bytes/pass':>13}{'median GB/s':>14}{'min GB/s':>11}"
            f"{'max GB/s':>11}{'spread':>9}  {'stability':<9}  {'% of spec':<34} check")
    lines = [head]
    for r in leg["rows"]:
        lines.append(
            f"{r['op']:<6}{r['bytes_per_pass']:>13,}{r['median_gbs']:>14.2f}"
            f"{r['min_gbs']:>11.2f}{r['max_gbs']:>11.2f}{r['spread']:>9.3f}  "
            f"{stability(r):<9}  {pct_line(r['median_gbs'], specs):<34} {r['check']}")
    return "\n".join(lines)


def peak_all(record):
    """The headline: the highest median GB/s among every checked row, with its
    device and op, or None when no row passed its check."""
    best = None
    for leg in record.get("legs", []):
        for r in leg["rows"]:
            if r["check"] != "ok":
                continue
            if best is None or r["median_gbs"] > best["median_gbs"]:
                best = {"device": leg["device"], "op": r["op"],
                        "median_gbs": r["median_gbs"],
                        "bytes_per_pass": r.get("bytes_per_pass"),
                        "stability": stability(r) if "spread" in r else None}
    return best


def summarize(record, specs):
    out = []
    for leg in record["legs"]:
        top = peak(leg["rows"])
        if top is None:
            out.append(f"peak ({leg['device']}): no op passed its check; no peak is reported")
        else:
            out.append(f"peak ({leg['device']}): {top:.2f} GB/s = {pct_line(top, specs)}")
    theoretical = record.get("theoretical") or {}
    headline = record.get("peak") or peak_all(record)
    if headline is None:
        out.append("measured bandwidth: no op passed its check; nothing is reported")
    elif theoretical.get("gbps"):
        out.append(
            f"measured bandwidth: {headline['median_gbs']:.2f} GB/s "
            f"({headline['device']} {headline['op']}) = "
            f"{100.0 * headline['median_gbs'] / theoretical['gbps']:.2f}% of theoretical "
            f"({theoretical['gbps']:g} GB/s, {theoretical['chip']}"
            + (f" {theoretical['variant']}" if theoretical.get("variant") else "")
            + f"; {theoretical['selection']})")
    else:
        out.append(f"measured bandwidth: {headline['median_gbs']:.2f} GB/s "
                   f"({headline['device']} {headline['op']}); theoretical spec unresolved"
                   + (f": {theoretical['reason']}" if theoretical.get("reason") else ""))
    return "\n".join(out)


# ---- self-test (no mlx) ------------------------------------------------------

class _FakeClock:
    def __init__(self):
        self.now = 0.0
        self.step = {}

    def __call__(self):
        return self.now

    def advance(self, key):
        self.now += self.step[key]


class _FakeArray:
    def __init__(self, data, dtype):
        self.data = data
        self.dtype = dtype
        self.shape = (len(data),)

    def __float__(self):
        return float(self.data[0])


class _FakeMX:
    """Just enough of an array module for the timed loop, with a scripted clock.

    eval() charges a per-op cost to the clock as if the op had moved its bytes
    at the scripted rate; the self-test sets the rate per op.
    """

    def __init__(self, clock):
        self._clock = clock
        self._last_op = None

    def set_default_device(self, device):
        self.device = device

    def synchronize(self):
        pass

    def ones(self, shape, dtype=None):
        return _FakeArray([1.0] * shape[0], dtype)

    def copy(self, a):
        self._last_op = ("copy", a)
        return _FakeArray(list(a.data), a.dtype)

    def sum(self, a):
        self._last_op = ("read", a)
        return _FakeArray([float(sum(a.data))], a.dtype)

    def full(self, shape, value, dtype=None):
        self._last_op = ("fill", None)
        return _FakeArray([float(value)] * shape[0], dtype)

    def eval(self, *arrays):
        op, _src = self._last_op
        self._clock.advance(op)
        if op == "triad" and getattr(self, "poison", False):
            arrays[0].data[0] = 99.0

    def array_equal(self, x, y):
        return x.data == y.data


def _fake_triad(clock, mx):
    def triad(a, b):
        out = _FakeArray([x + y for x, y in zip(a.data, b.data)], a.dtype)
        mx._last_op = ("triad", a)
        return out
    return triad


def self_test():
    failures = []

    def check(name, cond):
        print(f"  {'ok  ' if cond else 'FAIL'} {name}")
        if not cond:
            failures.append(name)

    print("bench_memory_bandwidth self-test (no mlx; timings scripted)")

    # byte accounting
    n = 1 << 30
    check("copy moves 2N", op_bytes("copy", n) == 2 * n)
    check("triad moves 3N", op_bytes("triad", n) == 3 * n)
    check("read moves N", op_bytes("read", n) == n)
    check("fill moves N", op_bytes("fill", n) == n)
    check("leg without triad needs N input + N output", leg_resident_bytes(["copy", "read", "fill"], n) == 2 * n)
    check("leg with triad needs 3N", leg_resident_bytes(["copy", "triad"], n) == 3 * n)

    # statistics and percentages
    s = stats([2e-6] * 5)
    check("median of equal passes", s["median_s"] == 2e-6 and s["spread"] == 1.0)
    s = stats([1.0, 1.0, 1.0, 1.0, 2.0])
    check("spread flags an unstable pass set", s["spread"] == 2.0 and s["spread"] > UNSTABLE_SPREAD)
    check("gbps = bytes / 1e9 / seconds", gbps(2 * n, 2e-6) == 2 * n / GB / 2e-6)
    check("percentage line covers every spec",
          pct_line(461.0, [614.0, 273.0]) == "75.08% of 614 GB/s; 168.86% of 273 GB/s")
    check("spec parser accepts a list", parse_specs("614, 273") == [614.0, 273.0])
    try:
        parse_specs("614, abc")
        check("spec parser rejects a non-number", False)
    except ValueError:
        check("spec parser rejects a non-number", True)
    try:
        parse_specs("0")
        check("spec parser rejects zero", False)
    except ValueError:
        check("spec parser rejects zero", True)

    # memory refusal
    try:
        ensure_memory(4 * GIB, 8 * GIB, 0.25)
        check("memory guard refuses an oversized working set", False)
    except MemoryRefusal:
        check("memory guard refuses an oversized working set", True)
    try:
        ensure_memory(GIB, 8 * GIB, 0.25)
        check("memory guard passes a fitting working set", True)
    except MemoryRefusal:
        check("memory guard passes a fitting working set", False)

    # the timed loop against a scripted clock: 1000 float32 = 4000 bytes per operand
    clock = _FakeClock()
    mx = _FakeMX(clock)
    mx.float32 = "float32"
    a = mx.ones((1000,), "float32")
    b = mx.ones((1000,), "float32")
    ops = make_ops(mx)
    ops["triad"] = _fake_triad(clock, mx)
    # scripted: copy at 4.0 GB/s (8000 B -> 2 us), read at 2.0 GB/s (4000 B -> 2 us),
    # fill at 1.0 GB/s (4000 B -> 4 us), triad at 3.0 GB/s (12000 B -> 4 us)
    clock.step.update({"copy": 2e-6, "read": 2e-6, "fill": 4e-6, "triad": 4e-6})
    checks = make_checks(mx, 1000)
    for op, want in (("copy", 4.0), ("read", 2.0), ("fill", 1.0), ("triad", 3.0)):
        seconds, ok = measure_op(mx, clock, ops[op], checks[op], a, b, warmup=2, passes=5)
        got = gbps(op_bytes(op, 4000), stats(seconds)["median_s"])
        check(f"{op}: scripted {want} GB/s measured {got:.2f}, check ok={ok}",
              ok and math.isclose(got, want, rel_tol=1e-9) and len(seconds) == 5)
    # warmup passes are not timed
    check("warmup passes advanced the clock but not the sample list", clock.now > 0)

    # a wrong output is BAD and leaves the peak
    mx.poison = True
    clock.step["triad"] = 1e-6  # would be the fastest row if it counted
    seconds, ok = measure_op(mx, clock, ops["triad"], checks["triad"], a, b, 0, 5)
    check("wrong triad output fails its check", ok is False)
    rows = [
        {"op": "copy", "check": "ok", "median_gbs": 4.0, "spread": 1.0},
        {"op": "triad", "check": "BAD" if not ok else "ok",
         "median_gbs": gbps(12000, statistics.median(seconds)), "spread": 1.0},
    ]
    check("peak ignores a BAD row", peak(rows) == 4.0)
    check("peak of no good rows is None", peak([{"op": "x", "check": "BAD", "median_gbs": 1.0}]) is None)
    rec = {"legs": [{"device": "gpu", "rows": rows}]}
    check("peak_all names the best checked row", peak_all(rec)["median_gbs"] == 4.0)

    # theoretical spec resolution
    check("chip from the Vulkan device name", chip_name("Apple M5 Max (G17C B1)") == "M5 Max")
    check("chip from the device-tree model",
          chip_name("Apple MacBook Pro (14-inch PROLED XDR, M5 Max, 2026)") == "M5 Max")
    check("chip without a tier", chip_name("Apple M4 (G16G B0)") == "M4")
    check("no Apple chip named", chip_name("AMD Radeon Graphics", "", None) is None)
    check("core count parsed from vulkaninfo", gpu_cores_from_vulkaninfo_text(
        "VkPhysicalDeviceShaderCoreProperties2AMD:\n\tactiveComputeUnitCount = 40\n") == 40)
    check("core count absent is None", gpu_cores_from_vulkaninfo_text("nothing here") is None)
    r40 = spec_for("M5 Max", gpu_cores=40)
    check("M5 Max 40 cores is 614 GB/s by core count",
          r40["gbps"] == 614.0 and r40["selection"] == "table: gpu cores")
    check("M5 Max 32 cores is 460 GB/s", spec_for("M5 Max", gpu_cores=32)["gbps"] == 460.0)
    # 128 GB reports about 121.9 GiB of MemTotal
    r128 = spec_for("M5 Max", gpu_cores=None, memory_bytes=127854240 * 1024)
    check("M5 Max 128 GB resolves to 614 GB/s by memory configuration",
          r128["gbps"] == 614.0 and r128["selection"] == "table: memory configuration (inference)")
    check("M5 Max 36 GB resolves to 460 GB/s by memory configuration",
          spec_for("M5 Max", gpu_cores=None, memory_bytes=36 * GIB)["gbps"] == 460.0)
    r_unknown = spec_for("M5 Max", gpu_cores=None, memory_bytes=None)
    check("M5 Max with nothing readable resolves to nothing, with a reason",
          r_unknown["gbps"] is None and "pass --gpu-cores or --spec-gbs" in r_unknown["reason"])
    check("M5 Pro is 307 GB/s", spec_for("M5 Pro")["gbps"] == 307.0)
    check("a chip outside the table resolves to nothing", spec_for("M1")["gbps"] is None)
    check("no chip resolves to nothing", spec_for(None)["gbps"] is None)
    specs_cli, t_cli = resolve_spec("614,273", None, None, None, None, None)
    check("--spec-gbs overrides the table and keeps a list",
          specs_cli == [614.0, 273.0] and t_cli["selection"] == "cli: --spec-gbs"
          and t_cli["gbps"] is None)
    _specs_one, t_one = resolve_spec("614", None, None, None, None, None)
    check("one --spec-gbs number is the theoretical spec", t_one["gbps"] == 614.0)
    specs_rt, t_rt = resolve_spec(None, None, "Apple MacBook Pro (M5 Max, 2026)",
                                  "Apple M5 Max (G17C B1)", None, 127854240 * 1024)
    check("default resolution reads the runtime facts",
          specs_rt == [614.0] and t_rt["chip"] == "M5 Max" and t_rt["source"]["url"])
    check("percentage line for no spec says so", "no theoretical spec" in pct_line(1.0, []))

    # receipt hygiene
    check("quiescent verdict", quiescence_verdict([0.1, 0.2, 0.2], 18, 0)["verdict"] == "quiescent")
    check("a model server makes the host busy", quiescence_verdict([0.1], 18, 1)["verdict"] == "busy")
    check("load over half the CPUs makes the host busy",
          quiescence_verdict([12.0], 18, 0)["verdict"] == "busy")
    check("nothing readable is unknown", quiescence_verdict(None, 18, None)["verdict"] == "unknown")
    try:
        sys.path.insert(0, str(Path(__file__).resolve().parent))
        from collect_common import Redactor
    except ImportError:
        Redactor = None
    if Redactor is not None:
        # a host named after a model word must not touch the chip and device names;
        # the path and address are built here so this file carries no real ones
        home = "/" + "home" + "/alice"
        addr = "203.0.113.7"  # RFC 5737 documentation address
        red = Redactor(hostname="m5", username="alice", home=home)
        dirty = {"uname": {"node": "m5"}, "model": "Apple MacBook Pro (M5 Max, 2026)",
                 "vulkaninfo": {"devices": [{"deviceName": "Apple M5 Max (G17C B1)"}]},
                 "provenance_line": f"harness=abc123 {home}/venv/libmlx.so {addr}",
                 "legs": [{"device": "gpu", "rows": [{"op": "read", "median_gbs": 500.0}]}]}
        clean, info = redact_record(dirty, red)
        text = json.dumps(clean)
        check("redaction applied and counted", info["applied"] and info["counts"])
        check("host and user names and home paths replaced",
              "alice" not in text and "[host]" in text and "[home]" in text)
        check("dotted-quad address replaced", addr not in text)
        check("chip, model and device names kept",
              clean["model"] == "Apple MacBook Pro (M5 Max, 2026)"
              and clean["vulkaninfo"]["devices"][0]["deviceName"] == "Apple M5 Max (G17C B1)")
        check("measurements untouched by redaction", clean["legs"][0]["rows"][0]["median_gbs"] == 500.0)
    else:
        check("collect_common.Redactor importable beside the script", False)

    if failures:
        print(f"SELF-TEST FAILED: {len(failures)} check(s): {failures}")
        return 1
    print("SELF-TEST OK")
    return 0


# ---- main -------------------------------------------------------------------

def _provenance(mx, expect_wheel, allow_unverified):
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from mlx_provenance import installed_provenance, provenance_line
    prov = installed_provenance(expect_wheel=expect_wheel)
    line = provenance_line(prov)
    print(line)
    verified = prov["verified"]
    if verified == "no-mlx":
        print("mlx is not importable in this interpreter; cannot benchmark.",
              file=sys.stderr)
        sys.exit(2)
    if verified == "match":
        return line, prov
    if verified == "mismatch" or not allow_unverified:
        print(f"REFUSING TO MEASURE: {prov['mismatch']}", file=sys.stderr)
        sys.exit(3)
    print(f"WARNING: measuring with provenance verified={verified}: "
          f"{prov['mismatch']}", file=sys.stderr)
    return line, prov


@contextlib.contextmanager
def hold_lock(path):
    """Hold an exclusive flock on `path` for the run (the host's GPU lock).

    A lock file the run created is removed on exit, so a diagnostic leaves
    nothing behind; a file that already existed is left in place.
    """
    if not path:
        yield None
        return
    import fcntl
    existed = os.path.exists(path)
    with open(path, "a+") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX)
        print(f"lock: holding {path}")
        try:
            yield handle
        finally:
            fcntl.flock(handle, fcntl.LOCK_UN)
    if not existed:
        try:
            os.unlink(path)
        except OSError:
            pass


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if "--self-test" in argv:
        return self_test()

    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--device", default="gpu",
                    help="comma list of gpu, cpu (default gpu)")
    ap.add_argument("--ops", default="copy,triad,read,fill",
                    help="comma list from copy,triad,read,fill")
    ap.add_argument("--gib", type=float, default=1.0,
                    help="size of one operand in GiB (default 1.0)")
    ap.add_argument("--dtype", default="float32", choices=DTYPES)
    ap.add_argument("--warmup", type=int, default=3)
    ap.add_argument("--passes", type=int, default=10)
    ap.add_argument("--spec-gbs", default=None,
                    help="comma list of theoretical spec bandwidths in GB/s; an "
                         "explicit number overrides the table (default: resolved "
                         "for the running part from the Apple spec table)")
    ap.add_argument("--gpu-cores", type=int, default=None,
                    help="GPU core count of the running part, for a chip sold "
                         "with more than one bandwidth (M5 Max: 32 or 40)")
    ap.add_argument("--max-frac", type=float, default=0.25,
                    help="refuse when the working set exceeds this fraction of "
                         "physical memory (default 0.25)")
    ap.add_argument("--wheel", default=None,
                    help="wheel file whose RECORD the loaded binaries must match")
    ap.add_argument("--allow-unverified", action="store_true",
                    help="measure with verified=unverified or no-metadata "
                         "(a source build); a mismatch still refuses")
    ap.add_argument("--lock", default=None,
                    help="path of an flock file to hold for the run "
                         "(the host's GPU lock)")
    ap.add_argument("--json", default=None, help="write the full record here")
    ap.add_argument("--quick", action="store_true",
                    help="0.25 GiB, 1 warmup, 3 passes")
    args = ap.parse_args(argv)

    if args.spec_gbs is not None:
        try:
            parse_specs(args.spec_gbs)
        except ValueError as exc:
            ap.error(str(exc))
    if args.gpu_cores is not None and args.gpu_cores < 1:
        ap.error("--gpu-cores must be >= 1")
    devices = [d.strip() for d in args.device.split(",") if d.strip()]
    for d in devices:
        if d not in ("gpu", "cpu"):
            ap.error(f"--device {d!r}: use gpu or cpu")
    ops = [o.strip() for o in args.ops.split(",") if o.strip()]
    for o in ops:
        if o not in OPS:
            ap.error(f"--ops {o!r}: choose from {', '.join(OPS)}")
    if args.quick:
        args.gib, args.warmup, args.passes = 0.25, 1, 3
    if args.gib <= 0 or args.warmup < 0 or args.passes < 1:
        ap.error("--gib must be > 0, --warmup >= 0, --passes >= 1")

    nbytes = int(args.gib * GIB) // DTYPE_WIDTH[args.dtype] * DTYPE_WIDTH[args.dtype]
    try:
        ensure_memory(leg_resident_bytes(ops, nbytes), physical_memory_bytes(), args.max_frac)
    except MemoryRefusal as exc:
        print(f"REFUSING TO MEASURE: {exc}", file=sys.stderr)
        return 4

    try:
        import mlx.core as mx
    except ImportError:
        mx = None
    provenance_line, prov = _provenance(mx, args.wheel, args.allow_unverified)

    env = environment()
    device_names = [d.get("deviceName", "") for d in env["vulkaninfo"].get("devices", [])]
    specs, theoretical = resolve_spec(
        args.spec_gbs, args.gpu_cores, env["model"], " ".join(device_names),
        vulkaninfo_text() if args.gpu_cores is None and args.spec_gbs is None else None,
        physical_memory_bytes())
    print("spec: " + (", ".join(f"{s:g} GB/s" for s in specs) if specs else "unresolved"))
    print(f"theoretical spec: {theoretical['gbps']:g} GB/s" if theoretical["gbps"]
          else "theoretical spec: UNKNOWN")
    print(f"  chip: {theoretical['chip'] or 'UNKNOWN'}"
          + (f" ({theoretical['variant']})" if theoretical["variant"] else ""))
    print(f"  selection: {theoretical['selection'] or 'none'}"
          + (f"; source: {theoretical['source'].get('url', theoretical['source'].get('kind'))}"
             if theoretical["selection"] else ""))
    if theoretical["reason"]:
        print(f"  reason: {theoretical['reason']}")
    print(f"model: {env['model'] or platform.platform()}")
    print(f"physical memory: {env['physical_memory_gib']:.1f} GiB")
    print(f"vulkan ICDs: {', '.join(env['vulkan_icds']) or 'none listed'}")
    if "devices" in env["vulkaninfo"]:
        for d in env["vulkaninfo"]["devices"]:
            print("vulkan device: " + ", ".join(
                f"{k}={d[k]}" for k in ("apiVersion", "deviceName", "driverName", "driverInfo")
                if k in d))
    else:
        print(f"vulkan devices: UNKNOWN ({env['vulkaninfo']['error']})")
    print(f"loadavg before: {env['loadavg']}")
    quiet = quiescence_verdict(env["loadavg"], os.cpu_count(), serving_process_count())
    print(f"quiescence: {quiet['verdict']} (serving_processes={quiet['serving_processes']}, "
          f"loadavg1={quiet['loadavg1']}, cpus={quiet['cpu_count']})")
    if quiet["verdict"] != "quiescent":
        print("WARNING: the host is not quiescent; a desktop or server in use "
              "shares the GPU and the memory bus with this run.", file=sys.stderr)
    temp_before = hottest_hwmon_temp()
    print(f"hottest hwmon before: {temp_before[0]} {temp_before[1]:.1f} C" if temp_before
          else "hottest hwmon before: UNKNOWN (no hwmon)")
    if env["env"]:
        print("env: " + " ".join(f"{k}={v}" for k, v in env["env"].items()))
    print(f"operand: {args.gib:g} GiB {args.dtype} x {len(ops)} ops, "
          f"warmup {args.warmup}, passes {args.passes}, "
          f"resident {leg_resident_bytes(ops, nbytes) / GIB:.2f} GiB")

    record = {"script": Path(__file__).name, "spec_gbs": specs,
              "theoretical": theoretical,
              "exact_command": " ".join([Path(sys.argv[0]).name, *argv]),
              "provenance_line": provenance_line, "provenance": prov,
              "gib": args.gib, "dtype": args.dtype, "warmup": args.warmup,
              "passes": args.passes,
              "timing": (f"perf_counter around op + mx.eval per pass; median of "
                         f"{args.passes} passes after {args.warmup} untimed; "
                         f"1 GB = 1e9 bytes"),
              "quiescence_before": quiet,
              "environment": env,
              "loadavg_before": env["loadavg"], "legs": []}
    rc = 0
    with hold_lock(args.lock):
        for device in devices:
            leg = run_leg(mx, time.perf_counter, getattr(mx, device), ops,
                          args.gib, args.dtype, args.warmup, args.passes)
            record["legs"].append(leg)
            print(f"\n== {device} ==")
            print(format_table(leg, specs))
            for r in leg["rows"]:
                print("result: " + json.dumps({
                    "device": device, "op": r["op"], "bytes_per_pass": r["bytes_per_pass"],
                    "median_gbs": round(r["median_gbs"], 3), "min_gbs": round(r["min_gbs"], 3),
                    "max_gbs": round(r["max_gbs"], 3), "spread": round(r["spread"], 4),
                    "stability": stability(r), "check": r["check"],
                    "theoretical_gbps": theoretical["gbps"],
                    "pct_of_theoretical": (round(100.0 * r["median_gbs"] / theoretical["gbps"], 2)
                                           if theoretical["gbps"] else None),
                    "pct_of_spec": {f"{s:g}": round(100.0 * r["median_gbs"] / s, 2) for s in specs},
                }, sort_keys=True))
                if r["check"] != "ok":
                    rc = 1

    record["peak"] = peak_all(record)
    print()
    print(summarize(record, specs))
    try:
        record["loadavg_after"] = [round(x, 2) for x in os.getloadavg()]
    except OSError:
        record["loadavg_after"] = None
    temp_after = hottest_hwmon_temp()
    record["hottest_hwmon_after"] = temp_after
    print(f"loadavg after: {record['loadavg_after']}")
    print(f"hottest hwmon after: {temp_after[0]} {temp_after[1]:.1f} C" if temp_after
          else "hottest hwmon after: UNKNOWN (no hwmon)")
    if args.json:
        record, redaction = redact_record(record)
        record["redaction"] = redaction
        Path(args.json).write_text(json.dumps(record, indent=1, sort_keys=True) + "\n")
        print(f"wrote {args.json} (redaction: "
              + ("applied" if redaction["applied"] else f"NOT applied: {redaction['reason']}")
              + ")")
        if not redaction["applied"]:
            print("WARNING: the receipt was written without redaction; copy "
                  "scripts/collect_common.py beside this script and re-run before "
                  "publishing it.", file=sys.stderr)
    if rc:
        print("At least one op failed its check; its row is BAD and must not be used.",
              file=sys.stderr)
    return rc


if __name__ == "__main__":
    sys.exit(main())
