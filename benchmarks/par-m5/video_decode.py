#!/usr/bin/env python3
"""Run and score step 1 of docs/parity-benchmark-runbooks.md (Python 3.11+).

On each boot of the same M5 Max, do the runbook setup through staging the
pinned tools (including building localbench on macOS). Instead of `measure
video ...`, run:

    sudo -v                                      # Omarchy only, after inspecting bench.py
    ./benchmarks/par-m5/video_decode.py capture "$BASE"

Check restoration and seal each private receipt as in the runbook. Copy the
macos/ receipt into the Omarchy BASE, verify both SHA256SUMS, then run:

    ./benchmarks/par-m5/video_decode.py compare "$BASE"

Compare exits 0 at or above 278.8%, 1 below, 2 for invalid or missing data.
Capture exits 0 only for a complete boot, not a parity verdict. Preserve
failed attempts; use a fresh BASE and pair label when restarting.
"""

import argparse
import datetime
import fcntl
import hashlib
import json
import math
import os
import platform
import pwd
import re
import subprocess
import tempfile
from decimal import Decimal
from pathlib import Path

import maclab
from parity_gate import M4_TARGETS, unique_keys

METRICS = ("decode-h264-1080p", "decode-hevc-4k")
TARGET = M4_TARGETS["HW Video Decode"]
BENCH = Path("omarchy-maclab/internal/agent/tests/bench")
MANIFEST = "7beba43b91374fd04239ec2b9229ae7cfc1e7ffddaea0963482506f8226d53dd"


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def output(*args):
    return subprocess.check_output(args, text=True, timeout=30).strip()


def preflight():
    if os.geteuid() == 0:
        raise ValueError("run as the desktop user, not root")
    host = platform.system(), platform.machine()
    if host == ("Darwin", "arm64"):
        if (output("sw_vers", "-productVersion") == "27.2.1"
                and output("sysctl", "-n", "hw.model") == "Mac17,11"
                and output("sysctl", "-n", "machdep.cpu.brand_string") == "Apple M5 Max"
                and output("sysctl", "-n", "hw.physicalcpu") == "18"
                and output("sysctl", "-n", "hw.memsize") == "137438953472"):
            return "macos"
    elif host == ("Linux", "aarch64"):
        board = Path("/proc/device-tree/compatible").read_bytes().split(b"\0")
        if {b"apple,k114c", b"apple,t6050"}.issubset(board) and output("nproc") == "18":
            if not re.match(r"ffmpeg version n?9\.1(?:[ -]|$)", output("/usr/bin/ffmpeg", "-version")):
                raise ValueError("requires FFmpeg 9.1")
            if not any(Path("/dev/dri").glob("renderD*")) or not any(Path("/dev").glob("media*")):
                raise ValueError("requires a render node and a media device")
            return "omarchy"
    raise ValueError("requires the runbook M5 Max on native macOS 27.2.1 or Omarchy")


def identity(side):
    pair, source, revision = [(side / key).read_text().strip() for key in ("pair", "source", "maclab")]
    if not pair or not re.fullmatch(r"[a-f0-9]{40}", source) or revision != maclab.COMMIT:
        raise ValueError(f"invalid pair, source or Mac Lab revision in {side}")
    return pair, source


def manifest(base):
    raw = (base / BENCH / "sets/bench-4.json").read_bytes()
    if hashlib.sha256(raw).hexdigest() != MANIFEST:
        raise ValueError("wrong bench-4 manifest")
    return json.loads(raw)


def assets(base, spec, side):
    ids = {fid for m in spec["metrics"] if m["id"] in METRICS for fid in m[side]["files"]}
    files = {f["id"]: f for f in spec["files"][side]}
    selected = []
    for name in sorted(ids):
        f = files[name]
        maclab.fetch(base / "artifacts", True, name, f["url"], f["sha256"], f["size"])
        selected.append({"name": name, "sha256": f["sha256"]})
    return selected


def now():
    return datetime.datetime.now(datetime.UTC).isoformat()


def gpu():
    lines = [line for line in output("vulkaninfo", "--summary").splitlines() if "G17C B1" in line]
    if not lines:
        raise ValueError("missing G17C B1")
    return "\n".join(lines) + "\n"


def run_native(base, side, out, files):
    # Use the native runners for thermal waits, setting/restoring conditions,
    # frame/surface checks and the 30-frame VA-API vs software readback.
    if side == "macos":
        (out / "artifacts").symlink_to(base / "artifacts")
        cmd = [base / "localbench", out, *METRICS]
        stdin = json.dumps(files).encode()
    else:
        # Pass the verified bytes, not a mutable script path, through sudo.
        runner = (base / BENCH / "bench.py").read_bytes()
        if hashlib.sha256(runner).hexdigest() != maclab.RUNNER:
            raise ValueError("wrong Mac Lab runner")
        stdin = b"import os; os.umask(0o022); os.environ['PATH']='/usr/bin'\n" + runner
        cmd = ["sudo", "-n", "timeout", "-k", "60s", "3600s", "/usr/bin/python3", "-IB", "-",
               "--set", base / BENCH / "sets/bench-4.json", "--list", "full",
               "--only", ",".join(METRICS), "--cache", base / "artifacts", "--out", out / "bench.json",
               "--gui-user", pwd.getpwuid(os.getuid()).pw_name, "--gui-env-file", base / "gui.env"]
    with (out / "command.log").open("x") as log, tempfile.TemporaryDirectory(dir="/var/tmp") as work:
        if side == "omarchy":
            print(gpu(), output("pacman", "-Q", "ffmpeg"), sha256(Path("/usr/bin/ffmpeg")), file=log)
            # No browser in this selection: only the runner needs access
            # to the scratch directory for the two readback checks.
            cmd.extend(["--work", work])
        print(now(), list(map(str, cmd)), file=log, flush=True)
        try:
            result = subprocess.run(cmd, input=stdin, stdout=log, stderr=subprocess.STDOUT,
                                    timeout=3720, check=False)
            print(now(), "exit", result.returncode, file=log)
            if result.returncode:
                raise ValueError(f"runner exited {result.returncode}; inspect {out}")
        finally:
            if side == "omarchy":
                (out / "reopen.txt").write_text(gpu())
            else:
                (out / "artifacts").unlink()


def capture(base):
    side = preflight()
    directory = base / side
    _, source = identity(directory)
    repo = Path(__file__).resolve().parents[2]
    if output("git", "-C", repo, "rev-parse", "HEAD") != source or output("git", "-C", repo, "status", "--porcelain"):
        raise ValueError("use the clean source commit recorded during setup")
    spec = manifest(base)
    files = assets(base, spec, side)
    out = directory / "video"
    out.mkdir(mode=0o700)
    with open("/tmp/m1-gpu.lock", "a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run_native(base, side, out, files)
    timings = readings(directory, spec)
    (out / "timings.json").write_text(json.dumps(timings, indent=2) + "\n")
    (out / "complete").write_text(now() + "\n")
    for key, value in timings.items():
        print(key, value["fps"], "frames/s OK")
    print(f"{side}: saved {out / 'timings.json'}")
    return 0


def load(path):
    return json.loads(path.read_text(), object_pairs_hook=unique_keys)


def number(value):
    return type(value) in (int, float) and math.isfinite(value)


def timed_decodes(out, side):
    # Keep untimed VA-API and software readback out of the measurements.
    # Mac Lab writes the commands in manifest order on both boots.
    name = "bench.log" if side == "macos" else "command.log"
    log = (out / name).read_text(errors="replace")
    if re.search(r"error (?:while decoding|submitting packet)|\b[1-9]\d* decode errors", log, re.IGNORECASE):
        raise ValueError(f"decode errors in {out / name}")
    if side == "macos":
        if "put back: true" not in log:
            raise ValueError("macOS settings not restored")
        return [part for part in re.split(r"(?m)^\$ ffmpeg ", log)[1:]
                if "-benchmark" in part.partition("\n")[0].split()]
    return [part for part in re.split(r"(?m)^-- ", log) if part.startswith("ffmpeg decode: exit 0 ")]


def raw_timing(log, side, frames, fps):
    # Recheck each timed surface and frame count against the native log,
    # not the API label alone. Row "seconds" includes setup and validation.
    if side == "macos":
        counts = re.findall(r"frame=\s*(\d+)", log)
        hardware = "Video: wrapped_avframe, videotoolbox_vld" in log.partition("Output #0")[2]
    else:
        counts = re.findall(r"(\d+) frames decoded; 0 decode errors", log)
        surfaces = re.findall(r"input from stream [^\]]*\] w:\d+ h:\d+ pixfmt:(\w+)", log)
        hardware = "VAAPI driver: v4l2-request" in log and set(surfaces) == {"vaapi"}
    if not hardware or not counts or int(counts[-1]) != frames:
        raise ValueError(f"{side}: expected {frames} hardware frames")
    times = re.findall(r"bench:\s*utime=([\d.]+)s\s+stime=([\d.]+)s\s+rtime=([\d.]+)s", log)
    if len(times) != 1:
        raise ValueError(f"{side}: expected one FFmpeg benchmark line per clip")
    user, system, wall = map(float, times[0])
    if (not all(map(math.isfinite, (user, system, wall))) or wall <= 0 or user > wall / 2
            or abs(frames / wall - fps) > 0.000500001):  # both writers round fps to 0.001
        raise ValueError(f"invalid FFmpeg timing: {side}")
    return {"frames": frames, "utime_s": user, "stime_s": system, "rtime_s": wall, "fps": fps}


def readings(directory, spec):
    side = directory.name
    out = directory / "video"
    c = load(out / "bench-conditions.json")
    busy = c["cpu_busy_percent"]
    if (c.get("refused") or c["on_ac"] is not True or not number(busy) or not 0 <= busy <= 5
            or c.get("backlight_percent") != 50
            or (side == "macos" and c["low_power_mode"] is not False)
            or (side == "omarchy" and c["power_profile"] != "balanced")):
        raise ValueError(f"invalid conditions: {side}")
    rows = load(out / "bench.json")
    metrics = [m for m in spec["metrics"] if m["id"] in METRICS]
    if sorted(r["metric"] for r in rows) != sorted(METRICS):
        raise ValueError(f"missing or duplicate metrics: {side}")
    by_id = {r["metric"]: r for r in rows}
    timings = {}
    for m, log in zip(metrics, timed_decodes(out, side), strict=True):
        row = by_id[m["id"]]
        fps = row["value"]
        if (row["set"] != "bench-4" or row["reason"] is not None
                or any(row[k] != m[k] for k in ("category", "unit", "version"))
                or row["higher_is_better"] is not True or row["api"] != m[side]["api"]
                or not number(fps) or fps <= 0 or not number(row["seconds"]) or row["seconds"] <= 0):
            raise ValueError(f"invalid {side} {m['id']}: {row['reason'] or 'bad receipt'}")
        timing = raw_timing(log, side, m["settings"]["frames"], fps)
        timings[m["id"]] = {"api": row["api"], **timing}
    return timings


def compare(base):
    mac, linux = base / "macos", base / "omarchy"
    if identity(mac) != identity(linux):
        raise ValueError("unmatched pair or source")
    spec = manifest(base)
    results = {}
    for directory in (mac, linux):
        out = directory / "video"
        if not (out / "complete").is_file():
            raise ValueError(f"incomplete capture: {directory.name}")
        raw = readings(directory, spec)
        if load(out / "timings.json") != raw:
            raise ValueError(f"timings disagree with native logs: {directory.name}")
        results[directory.name] = raw
    a, b = results["macos"], results["omarchy"]
    # Both clips count equally. Compare the squared products before rounding
    # or taking the square root so the exact target is a pass.
    numerator = denominator = Decimal(1)
    for key in METRICS:
        vt, va = (Decimal(str(t[key]["fps"])) for t in (a, b))
        numerator *= 100 * va
        denominator *= vt
        print(f"{key}: VA-API {va} / VideoToolbox {vt} frames/s = {100 * va / vt:.4f}%")
    score = (numerator / denominator).sqrt()
    passed = numerator >= TARGET ** 2 * denominator
    print(f"{'PASS' if passed else 'FAIL'} HW Video Decode: M5 Max={score:.6f}%, "
          f"M4 target={TARGET}% (delta {score - TARGET:+.6f} pp)")
    return 0 if passed else 1


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("action", choices=("capture", "compare"))
    parser.add_argument("base", type=Path, help="private BASE directory from the runbook")
    args = parser.parse_args(argv)
    try:
        base = args.base.resolve()
        return capture(base) if args.action == "capture" else compare(base)
    except (OSError, subprocess.SubprocessError, KeyError, TypeError, ValueError, OverflowError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    raise SystemExit(main())
