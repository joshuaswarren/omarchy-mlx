#!/usr/bin/env python3
"""Run the eight Aurora/Omarchy parity groups on an idle, dedicated M5 Max.

    ./run.py --list
    ./run.py --prepare                  # optional: populate the SHA-256 cache
    ./run.py --offline                  # reuse the cache, including Mac Lab

By default missing inputs are fetched before the run. Requires Python 3.11+,
an unprivileged Linux session on AC, internal NVMe scratch (8 GiB fio file),
FFmpeg with VA-API, macsmc PSTR, Rusticl and the omarchy-mlx package. Leave
power settings balanced and the display at half brightness. No settings are
changed. Only bench.json, bench-conditions.json and provenance.json are public;
private.log may contain paths or device details. Any unmeasured row fails CI.
"""

import argparse
import json
import math
import os
import platform
import re
import signal
import subprocess
import sys
import tempfile
from pathlib import Path

import gpu
import maclab

# Keep presentation groups separate from the native bench-3 category field.
# In particular, MotionMark and clpeak both have category "GPU" in bench.json.
GROUPS = {
    "HW Video Decode": ("decode-h264-1080p", "decode-hevc-4k"),
    "Energy": ("power-idle", "power-playback-1080p", "power-all-core"),
    "NVMe": ("fio-seq-read", "fio-seq-write", "fio-rand-read-4k", "fio-rand-write-4k"),
    "GPU Compute AI": ("clpeak-global-bandwidth", "clpeak-fp32", "llama-prompt-gpu",
                       "llama-gen-gpu", "mlx-matmul-fp16"),
    "RAM": ("stream-copy", "stream-triad"),
    "CPU": ("coremark-single", "coremark-all", "7zip"),
    "Web": ("speedometer", "jetstream"),
    "GPU Web/2D": ("motionmark",),
}


def selected(lab, bset):
    ids = [name for group in GROUPS.values() for name in group]
    # Preserve the set's order, per-run fio scratch reuse and thermal procedure.
    metrics = lab.selected(bset, "full", ids)
    if any(m["id"] not in lab.METRICS for m in metrics):
        raise ValueError("Mac Lab is missing a requested benchmark")
    return metrics


def check_host(scratch):
    if platform.system() != "Linux" or platform.machine() != "aarch64":
        raise ValueError("requires an M5 Max running Aurora/Omarchy Linux")
    tree = Path("/proc/device-tree")
    tokens = (tree / "compatible").read_bytes().split(b"\0")
    # M5 Pro also reports T6050. Require the Max GPU or a Max board as well.
    gpu_ids = [p.read_bytes().split(b"\0") for p in tree.glob("**/gpu@*/compatible")]
    if b"apple,t6050" not in tokens or not (
        any(re.fullmatch(rb"apple,[jk]\d+c", t) for t in tokens)
        or any(b"apple,agx-g17c" in ids for ids in gpu_ids)
    ):
        raise ValueError("requires Apple M5 Max (T6050/G17C)")
    if os.geteuid() == 0:
        raise ValueError("run as the desktop user, not root")
    source = subprocess.check_output(
        ["findmnt", "-nro", "SOURCE", "--target", scratch], text=True, timeout=10
    ).strip()
    if not re.fullmatch(r"/dev/nvme\d+n\d+(?:p\d+)?(?:\[.*\])?", source):
        raise ValueError("--scratch must be on the internal NVMe, not tmpfs or an external disk")


def conditions(lab, host):
    # Mac Lab's root agent sets the profile/backlight and stops the idle daemon.
    # An interactive machine or CI runner must not be reconfigured by this CLI.
    ac, battery = lab.on_ac(host)
    if not ac:
        raise ValueError("connect AC power before benchmarking")
    busy = lab.busy(host)
    if busy > lab.BUSY_LIMIT:
        raise ValueError("machine is not idle")
    profile = host.run(["powerprofilesctl", "get"], timeout=5)
    if profile.code == 0 and profile.out.strip() != lab.POWER_PROFILE:
        raise ValueError("select the balanced power profile before benchmarking")
    brightness = None
    for path in host.glob("sys/class/backlight/*/max_brightness"):
        maximum = int(host.read(path) or 0)
        current = int(host.read(str(Path(path).with_name("brightness"))) or -1)
        if maximum <= 0 or current != round(maximum * lab.BRIGHTNESS):
            raise ValueError("set the display to half brightness before benchmarking")
        brightness = round(lab.BRIGHTNESS * 100)
    return {"set": "bench-3", "list": "full", "refused": None, "on_ac": ac,
            "battery": battery, "cpu_busy_percent": round(busy, 1),
            "power_profile": lab.POWER_PROFILE if profile.code == 0 else None,
            "backlight_percent": brightness}


def save(path, value):
    path.write_text(json.dumps(value, allow_nan=False, indent=2) + "\n")


def complete(metrics, rows):
    # The lab considers some missing-driver results non-fatal. Parity needs
    # an actual measurement for every row, including the slow or absent ones.
    if [r["metric"] for r in rows] != [m["id"] for m in metrics]:
        return False
    for row in rows:
        value = row["value"]
        if (row["reason"] is not None or type(value) not in (int, float)
                or not math.isfinite(value) or value <= 0):
            return False
    return True


def measure(lab, bset, metrics, cache, work, out, offline=False):
    host = lab.Host()
    try:
        lock = host.lock("tmp/m1-gpu.lock")
    except lab.Refused as exc:
        raise ValueError("another benchmark holds the GPU lock") from exc
    with lock:
        cond = conditions(lab, host)
        out.mkdir(mode=0o700, parents=True, exist_ok=False)
        save(out / "bench-conditions.json", cond)
        rows = []
        evidence = gpu.provenance(maclab.COMMIT, bset)
        evidence.update(groups=GROUPS, temp_c_before=lab.cpu_temp(host),
                        command="python3 benchmarks/par-m5/run.py" + (" --offline" if offline else "")
                                + " --scratch <nvme> --cache <cache> --out <output>")
        impl = dict(lab.METRICS)
        impl["mlx-matmul-fp16"] = gpu.matmul(lab, evidence)
        with (out / "private.log").open("x") as log:
            ctx = lab.Ctx(host, bset, cache, work, log=log)
            try:
                lab.run_list(metrics, ctx, cool=lab.cool_down, impl=impl, out=rows)
            finally:
                save(out / "bench.json", rows)
                evidence["temp_c_after"] = lab.cpu_temp(host)
                save(out / "provenance.json", evidence)
        for row in rows:
            print(row["metric"], row["reason"] or "ok")
        return 0 if complete(metrics, rows) else 1


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--list", action="store_true", help="show the parity plan without running or downloading")
    mode.add_argument("--prepare", action="store_true", help="cache and verify inputs without measuring")
    parser.add_argument("--cache", type=Path, default=Path.home() / ".cache/par-m5")
    parser.add_argument("--offline", action="store_true", help="refuse missing or corrupt cache entries")
    parser.add_argument("--scratch", type=Path, default=Path.home(), help="parent of disposable work directory")
    parser.add_argument("--out", type=Path, default=Path(".work/par-m5"), help="new receipt directory (default: .work/par-m5)")
    args = parser.parse_args(argv)
    if args.list:
        print(json.dumps(GROUPS, indent=2))
        return 0
    if not args.prepare:
        check_host(args.scratch)
        if args.out.exists():
            raise ValueError("--out must be a new directory")
    cache = args.cache.resolve()
    lab, bset = maclab.load(cache, args.offline)
    metrics = selected(lab, bset)
    maclab.prepare(cache, bset, metrics, args.offline)
    if args.prepare:
        return 0
    with tempfile.TemporaryDirectory(dir=args.scratch.resolve(), prefix="par-m5-") as work:
        return measure(lab, bset, metrics, cache, Path(work), args.out, args.offline)


if __name__ == "__main__":
    signal.signal(signal.SIGTERM, signal.default_int_handler)
    try:
        sys.exit(main())
    except (OSError, ValueError, subprocess.SubprocessError) as exc:
        sys.exit(f"par-m5: {exc}")
