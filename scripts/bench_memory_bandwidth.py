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

The spec is a parameter, because the number differs per part:
--spec-gbs 614 is the 128 GB 40-core-GPU M5 Max; --spec-gbs 273 is the DGX
Spark (GB10). The percentage is printed for every spec given.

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
DEFAULT_SPEC = "614"  # 128 GB 40-core-GPU M5 Max, GB/s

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
    return "; ".join(f"{100.0 * gbs_value / s:.2f}% of {s:g} GB/s" for s in specs)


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
    return {k: v for k, v in sorted(os.environ.items())
            if k.startswith(("MLX_", "VK_", "Metal", "MTL_"))}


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


def environment():
    load = None
    try:
        load = [round(x, 2) for x in os.getloadavg()]
    except OSError:
        pass
    return {
        "uname": list(platform.uname()),
        "device_tree_model": device_tree_model(),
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


def summarize(record, specs):
    out = []
    for leg in record["legs"]:
        top = peak(leg["rows"])
        if top is None:
            out.append(f"peak ({leg['device']}): no op passed its check; no peak is reported")
        else:
            out.append(f"peak ({leg['device']}): {top:.2f} GB/s = {pct_line(top, specs)}")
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
    ap.add_argument("--spec-gbs", default=DEFAULT_SPEC,
                    help="comma list of spec bandwidths in GB/s "
                         f"(default {DEFAULT_SPEC}: the 128 GB 40-core-GPU M5 Max)")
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

    try:
        specs = parse_specs(args.spec_gbs)
    except ValueError as exc:
        ap.error(str(exc))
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
    _provenance(mx, args.wheel, args.allow_unverified)

    env = environment()
    print("spec: " + ", ".join(f"{s:g} GB/s" for s in specs))
    print(f"model: {env['device_tree_model'] or platform.platform()}")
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
    temp_before = hottest_hwmon_temp()
    print(f"hottest hwmon before: {temp_before[0]} {temp_before[1]:.1f} C" if temp_before
          else "hottest hwmon before: UNKNOWN (no hwmon)")
    if env["env"]:
        print("env: " + " ".join(f"{k}={v}" for k, v in env["env"].items()))
    print(f"operand: {args.gib:g} GiB {args.dtype} x {len(ops)} ops, "
          f"warmup {args.warmup}, passes {args.passes}, "
          f"resident {leg_resident_bytes(ops, nbytes) / GIB:.2f} GiB")

    record = {"script": Path(__file__).name, "spec_gbs": specs,
              "gib": args.gib, "dtype": args.dtype, "warmup": args.warmup,
              "passes": args.passes, "environment": env,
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
                    "pct_of_spec": {f"{s:g}": round(100.0 * r["median_gbs"] / s, 2) for s in specs},
                }, sort_keys=True))
                if r["check"] != "ok":
                    rc = 1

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
        Path(args.json).write_text(json.dumps(record, indent=1, sort_keys=True) + "\n")
        print(f"wrote {args.json}")
    if rc:
        print("At least one op failed its check; its row is BAD and must not be used.",
              file=sys.stderr)
    return rc


if __name__ == "__main__":
    sys.exit(main())
