#!/usr/bin/env python3
"""Reproducible CPU benchmark: EEMBC CoreMark and 7-Zip, with a JSON receipt.

One command, no manual steps:

    python3 benchmarks/cpu_bench.py

The script downloads SHA-256-pinned upstream sources, builds them with the
system toolchain, runs CoreMark (1-core and all-core) and the 7-Zip
compression/decompression benchmark (1-thread and all-threads), and writes one
self-contained JSON receipt plus the raw per-run logs. No Homebrew, no pip,
nothing but the compiler toolchain and the Python 3 standard library.

Receipt: benchmarks/results/cpu-<UTC timestamp>.json (a copy as latest.json),
logs beside it, pinned sources and builds cached under results/work/. Repeated
runs reuse the cache and only rebuild when the pinned source or the build
command changes.

First target: Apple M5 Max on macOS. Also runs unchanged on Apple silicon and
x86_64 Linux. The receipt never contains a hostname, serial number, username,
home path, or IP address; the host is recorded as a placeholder.

Options (all optional): --output PATH, --threads N, --coremark-iterations N,
--work-dir PATH, --clean, --self-test, --version.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import re
import shutil
import subprocess
import sys
import tarfile
import tempfile
import time
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

SCHEMA = "omarchy-mlx.cpu-bench/1"
SCRIPT_VERSION = "1.0.0"

# Pinned upstream sources. Both hashes were taken from the artifacts this
# script downloads; the receipt repeats them so any reader can re-verify.
COREMARK_VERSION = "1.02"
COREMARK_COMMIT = "96a71e474305e2ba177bcc5427a46f5429582bc8"
COREMARK_URL = f"https://github.com/eembc/coremark/archive/{COREMARK_COMMIT}.tar.gz"
COREMARK_SHA256 = "ea88c9859f58d4831784b2523a7cde7b4706b7024d8605a7adeae0867bcef240"

SEVENZIP_VERSION = "26.06"
SEVENZIP_RELEASE = "7z" + SEVENZIP_VERSION.replace(".", "") + "-src.tar.xz"
SEVENZIP_URLS = (
    f"https://github.com/ip7z/7zip/releases/download/{SEVENZIP_VERSION}/{SEVENZIP_RELEASE}",
    f"https://archive.7-zip.org/7z{SEVENZIP_VERSION.replace('.', '')}/{SEVENZIP_RELEASE}",
)
SEVENZIP_SHA256 = "a4e374c8f864f51df48c2cfd0e1413ec3b2ea030deae852d6a655402ebb61ac4"

# Standard "2K performance run": seeds 0, 0, 102 give the published seedcrc
# 0xe9f5 with datasize 666, so the binary validates its result CRCs against
# the constants compiled into core_main.c when the run is long enough.
COREMARK_SEEDS = ("0", "0", "102")
COREMARK_PROBE_ITERATIONS = 20000
# Calibration targets 13 s so host noise cannot drop the measured run under
# CoreMark's 10 s validity floor; a run that still falls short is retried with
# scaled-up iterations before the receipt fails.
COREMARK_TARGET_SECONDS = 13.0
COOLDOWN_SECONDS = 10.0  # idle gap between the four benchmarks
DOWNLOAD_TIMEOUT = 300
BUILD_TIMEOUT = 3600
RUN_TIMEOUT = 3600

# The posix port times with clock_gettime(CLOCK_REALTIME) (USE_CLOCK defaults
# to 0), so the pthread all-core run measures wall time and its aggregate
# score scales with cores.
SEVENZIP_OUTPUT_DIRS = {
    "cmpl_mac_arm64.mak": "b/m_arm64",
    "cmpl_mac_x64.mak": "b/m_x64",
    "cmpl_clang.mak": "b/c",
    "cmpl_gcc.mak": "b/g",
}


class BenchError(Exception):
    """A step failed; the message is safe to show and to record."""


def log(msg: str) -> None:
    print(f"[cpu_bench] {msg}", flush=True)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def run_cmd(cmd, cwd=None, timeout=RUN_TIMEOUT):
    """Run a command; return (returncode, combined output). Never raises for rc != 0."""
    try:
        text = subprocess.run(
            [str(part) for part in cmd],
            cwd=str(cwd) if cwd else None,
            timeout=timeout,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            errors="replace",
            check=False,
        )
    except subprocess.TimeoutExpired as exc:
        raise BenchError(f"timed out after {timeout}s: {' '.join(map(str, cmd))}") from exc
    except OSError as exc:
        raise BenchError(f"could not run {' '.join(map(str, cmd))}: {exc}") from exc
    return text.returncode, text.stdout or ""


def run_cmd_checked(cmd, cwd=None, timeout=RUN_TIMEOUT, what="command"):
    rc, out = run_cmd(cmd, cwd=cwd, timeout=timeout)
    if rc != 0:
        raise BenchError(
            f"{what} failed (rc={rc}): {' '.join(map(str, cmd))}\n{out[-2000:]}"
        )
    return out


def download(urls, dest: Path, expected_sha256: str) -> Path:
    """Fetch `urls` in order until one yields a file with the pinned hash."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and sha256_file(dest) == expected_sha256:
        return dest
    problems = []
    for url in urls:
        try:
            log(f"downloading {url}")
            with urllib.request.urlopen(url, timeout=DOWNLOAD_TIMEOUT) as resp:
                data = resp.read()
        except Exception as exc:  # noqa: BLE001 - recorded, then the next mirror is tried
            problems.append(f"{url}: {exc}")
            continue
        if hashlib.sha256(data).hexdigest() != expected_sha256:
            problems.append(f"{url}: sha256 mismatch")
            continue
        tmp = dest.with_suffix(dest.suffix + ".part")
        tmp.write_bytes(data)
        os.replace(tmp, dest)
        return dest
    raise BenchError("could not download a verified source archive:\n" + "\n".join(problems))


def extract_archive(archive: Path, dest: Path) -> None:
    """Extract a source tarball, stripping a single shared top directory."""
    dest.mkdir(parents=True, exist_ok=True)
    with tarfile.open(archive, "r:*") as tf:
        members = tf.getmembers()
        tops = {m.name.split("/", 1)[0] for m in members}
        strip = 1 if len(tops) == 1 and any("/" in m.name for m in members) else 0
        for m in members:
            name = m.name
            if strip:
                parts = name.split("/")
                if len(parts) <= 1:
                    continue  # the shared top directory itself
                name = "/".join(parts[1:])
            parts = [p for p in name.split("/") if p not in ("", ".")]
            if not parts or ".." in parts:
                raise BenchError(f"unsafe path in archive: {m.name!r}")
            target = dest.joinpath(*parts)
            if m.isdir():
                target.mkdir(parents=True, exist_ok=True)
                continue
            if m.issym() or m.islnk():
                raise BenchError(f"unexpected link member in archive: {m.name!r}")
            if not m.isfile():
                raise BenchError(f"unsupported member type in archive: {m.name!r}")
            target.parent.mkdir(parents=True, exist_ok=True)
            src = tf.extractfile(m)
            with open(target, "wb") as out:
                shutil.copyfileobj(src, out)
            os.chmod(target, 0o755 if m.mode & 0o111 else 0o644)


def sysctl_int(name: str):
    if platform.system() != "Darwin":
        return None
    rc, out = run_cmd(["sysctl", "-n", name], timeout=30)
    if rc != 0:
        return None
    try:
        return int(out.strip())
    except ValueError:
        return None


def sysctl_str(name: str):
    if platform.system() != "Darwin":
        return None
    rc, out = run_cmd(["sysctl", "-n", name], timeout=30)
    if rc != 0:
        return None
    return out.strip() or None


def cpu_threads() -> int:
    n = sysctl_int("hw.ncpu")
    if n:
        return n
    try:
        return len(os.sched_getaffinity(0))
    except AttributeError:
        return os.cpu_count() or 1


def chip_info() -> dict:
    info = {"name": None, "arch": platform.machine() or None, "compatibles": []}
    brand = sysctl_str("machdep.cpu.brand_string")
    if brand:
        info["name"] = brand
    try:
        raw = (
            Path("/proc/device-tree/compatible").read_bytes()
            .replace(b"\x00", b" ")
            .decode("utf-8", "replace")
            .split()
        )
        info["compatibles"] = raw
        if not info["name"] and raw:
            info["name"] = raw[-1]
    except OSError:
        pass
    if not info["name"]:
        try:
            for line in Path("/proc/cpuinfo").read_text().splitlines():
                m = re.match(r"model name\s*:\s*(.+)", line)
                if m:
                    info["name"] = m.group(1).strip()
                    break
        except OSError:
            pass
    return info


def memory_bytes():
    n = sysctl_int("hw.memsize")
    if n:
        return n
    try:
        for line in Path("/proc/meminfo").read_text().splitlines():
            if line.startswith("MemTotal:"):
                return int(line.split()[1]) * 1024
    except (OSError, ValueError, IndexError):
        pass
    return None


def os_info() -> dict:
    system = platform.system()
    info = {
        "system": system,
        "kernel_release": platform.release() or None,
        "version": None,
        "build": None,
    }
    if system == "Darwin":
        rc, out = run_cmd(["sw_vers", "-productVersion"], timeout=30)
        if rc == 0:
            info["version"] = out.strip()
        rc, out = run_cmd(["sw_vers", "-buildVersion"], timeout=30)
        if rc == 0:
            info["build"] = out.strip()
    elif system == "Linux":
        try:
            for line in Path("/etc/os-release").read_text().splitlines():
                if line.startswith("PRETTY_NAME="):
                    info["version"] = line.split("=", 1)[1].strip().strip('"')
                    break
        except OSError:
            pass
    return info


def first_line(cmd):
    try:
        rc, out = run_cmd(cmd, timeout=60)
    except BenchError:
        return None
    if rc != 0:
        return None
    for line in out.splitlines():
        line = line.strip()
        if line:
            return line
    return None


def toolchain_info() -> dict:
    return {
        "cc": first_line(["cc", "--version"]),
        "cxx": first_line(["clang++", "--version"]) or first_line(["c++", "--version"]),
        "make": first_line(["make", "--version"]),
        "python": sys.version.split()[0],
    }


def power_source():
    """'AC Power' / 'Battery Power' verdict only; raw pmset output is not recorded."""
    if platform.system() == "Darwin":
        rc, out = run_cmd(["pmset", "-g", "batt"], timeout=30)
        if rc == 0:
            m = re.search(r"Now drawing from '([^']+)'", out)
            if m:
                return m.group(1)
        return None
    ac = battery = False
    try:
        for supply in Path("/sys/class/power_supply").iterdir():
            if supply.name.startswith("A"):
                try:
                    ac = ac or supply.joinpath("online").read_text().strip() == "1"
                except OSError:
                    continue
            elif supply.name.startswith("B"):
                battery = True
    except OSError:
        return None
    if ac:
        return "AC Power"
    if battery:
        return "Battery Power"
    return None


def git_info(repo_root: Path) -> dict:
    info = {"source_commit": None, "source_dirty": None}
    try:
        rc, out = run_cmd(["git", "rev-parse", "HEAD"], cwd=repo_root, timeout=60)
        if rc == 0:
            info["source_commit"] = out.strip()
        rc, out = run_cmd(
            ["git", "status", "--porcelain", "--untracked-files=no"],
            cwd=repo_root,
            timeout=120,
        )
        if rc == 0:
            info["source_dirty"] = bool(out.strip())
    except BenchError:
        pass
    return info


class PathScrubber:
    """Rewrite absolute paths so receipts never carry home or host paths.

    Known roots become stable placeholders (`<work>`, `<out>`, `<repo>`,
    `<home>`); any other absolute path collapses to `<external>/<basename>`.
    The same substitution runs over error text, because compiler output
    routinely embeds absolute source paths.
    """

    def __init__(self, repo_root: Path, work: Path, outdir: Path):
        subs = []
        for label, root in (
            ("<work>", work),
            ("<out>", outdir),
            ("<repo>", repo_root),
            ("<home>", Path.home()),
        ):
            if root is None:
                continue
            try:
                subs.append((str(Path(root).resolve()), label))
            except OSError:
                continue
        subs.sort(key=lambda kv: len(kv[0]), reverse=True)  # nested roots win
        self.subs = subs

    def token(self, part) -> str:
        text = str(part)
        for root, label in self.subs:
            if text == root:
                return label
            if text.startswith(root + os.sep):
                rest = text[len(root) + 1:].replace(os.sep, "/")
                return f"{label}/{rest}"
        if os.path.isabs(text):
            return "<external>/" + os.path.basename(text)
        return text

    def cmd(self, cmd) -> list:
        return [self.token(part) for part in cmd]

    def text(self, blob: str) -> str:
        # Boundary-aware root replacement, then collapse any remaining
        # home-directory spelling. Compiler diagnostics also embed system
        # paths (/usr/include, Xcode SDKs); those are not host-identifying,
        # but every /home|Users|root/<user> form is.
        for root, label in self.subs:
            pattern = re.escape(root) + r"(?=[/\\'\"\s:,;)\]}]|$)"
            blob = re.sub(pattern, label, blob)
        blob = re.sub(
            r"(?<![\w.])/(?:home|Users|root)/[A-Za-z0-9_.@-]+(?=[/\\'\"\s:,;)\]}]|$)",
            "<home>",
            blob,
        )
        return blob


# ---------------------------------------------------------------------------
# Tool builds
# ---------------------------------------------------------------------------

def coremark_build_cmd(src, port_dir: str, threads_total: int, jobs: int) -> list:
    # One binary serves both runs: compiled for N pthread contexts, the M1
    # argument clamps default_num_contexts to 1 for the single-core run.
    return [
        "make", "-C", src, f"PORT_DIR={port_dir}", "CC=cc",
        f"XCFLAGS=-DMULTITHREAD={threads_total} -DUSE_PTHREAD -pthread",
        "-j", str(jobs), "compile",
    ]


def load_stamp(marker: Path):
    if not marker.exists():
        return None
    try:
        return json.loads(marker.read_text())
    except (OSError, ValueError):
        return None


def build_env_fingerprint() -> dict:
    """Environment inputs that change what a build produces; part of the
    cache stamp so a changed toolchain or SDK forces a rebuild."""
    fingerprint = {
        "platform": sys.platform,
        "machine": platform.machine(),
        "python": sys.version.split()[0],
    }
    for name in (
        "CC", "CXX", "CFLAGS", "CXXFLAGS", "LDFLAGS", "SDKROOT",
        "MACOSX_DEPLOYMENT_TARGET", "IPHONEOS_DEPLOYMENT_TARGET",
    ):
        value = os.environ.get(name)
        if value:
            fingerprint[name] = value
    return fingerprint


def ensure_coremark(work: Path, threads_total: int, toolchain: dict, scrubber) -> dict:
    system = platform.system()
    port_dir = {"Darwin": "macos", "Linux": "linux", "FreeBSD": "freebsd"}.get(system)
    if port_dir is None:
        raise BenchError(f"CoreMark port: no bundled port for {system}")
    archive = work / "downloads" / f"coremark-{COREMARK_COMMIT[:12]}.tar.gz"
    download([COREMARK_URL], archive, COREMARK_SHA256)
    src = work / "src" / f"coremark-{COREMARK_COMMIT[:12]}"
    binary = src / "coremark.exe"
    jobs = min(os.cpu_count() or 4, 8)
    build_cmd = coremark_build_cmd(src, port_dir, threads_total, jobs)
    marker = src / ".cpu_bench-build-stamp.json"
    stamp = {
        "tool": "coremark",
        "source_sha256": COREMARK_SHA256,
        "multithread": threads_total,
        "compiler": toolchain.get("cc"),
        "platform": build_env_fingerprint(),
        "build": [str(p) for p in build_cmd],
    }
    build_log = work / "logs" / "coremark-build.log"
    build_log.parent.mkdir(parents=True, exist_ok=True)
    if binary.exists() and load_stamp(marker) == stamp:
        log(f"reusing cached CoreMark {COREMARK_VERSION} build")
        if not build_log.exists():
            build_log.write_text("cached build reused; stamp matches\n")
    else:
        if src.exists():
            shutil.rmtree(src)
        extract_archive(archive, src)
        log(f"building CoreMark {COREMARK_VERSION} ({port_dir} port, up to {threads_total} pthread contexts)")
        out = run_cmd_checked(build_cmd, cwd=src, timeout=BUILD_TIMEOUT, what="CoreMark build")
        build_log.write_text(out)
        if not binary.exists():
            raise BenchError("CoreMark build finished but coremark.exe is missing")
        # The stamp lands only after a successful build, so a failed compile
        # can never poison the cache.
        marker.write_text(json.dumps(stamp, indent=2, sort_keys=True))
    return {
        "kind": "eembc-coremark",
        "version": COREMARK_VERSION,
        "source_commit": COREMARK_COMMIT,
        "url": COREMARK_URL,
        "sha256": COREMARK_SHA256,
        "port_dir": port_dir,
        "build_command": scrubber.cmd(build_cmd),
        "binary": binary,
        "build_log": build_log,
    }


def sevenzip_build_cmd(alone2: Path, mak: str, jobs: int) -> list:
    return ["make", "-C", alone2, "-f", f"../../{mak}", "-j", str(jobs), "all"]


def sevenzip_mak(system: str, machine: str, toolchain: dict):
    if system == "Darwin":
        return "cmpl_mac_arm64.mak" if machine == "arm64" else "cmpl_mac_x64.mak"
    if system == "Linux" and machine in ("arm64", "aarch64", "x86_64"):
        return "cmpl_clang.mak" if toolchain.get("cxx") else "cmpl_gcc.mak"
    return None


def ensure_7zip(work: Path, toolchain: dict, scrubber) -> dict:
    system, machine = platform.system(), platform.machine()
    mak = sevenzip_mak(system, machine, toolchain)
    if mak is None:
        raise BenchError(f"7-Zip build: no supported configuration for {system}/{machine}")
    archive = work / "downloads" / SEVENZIP_RELEASE
    download(SEVENZIP_URLS, archive, SEVENZIP_SHA256)
    src = work / "src" / f"7zip-{SEVENZIP_VERSION}"
    alone2 = src / "CPP" / "7zip" / "Bundles" / "Alone2"
    out_dir = SEVENZIP_OUTPUT_DIRS[mak]
    binary = alone2 / out_dir / "7zz"
    jobs = min(os.cpu_count() or 4, 8)
    build_cmd = sevenzip_build_cmd(alone2, mak, jobs)
    marker = src / ".cpu_bench-build-stamp.json"
    stamp = {
        "tool": "7zip",
        "source_sha256": SEVENZIP_SHA256,
        "mak": mak,
        "compiler": toolchain.get("cxx"),
        "platform": build_env_fingerprint(),
        "build": [str(p) for p in build_cmd],
    }
    build_log = work / "logs" / "7zip-build.log"
    build_log.parent.mkdir(parents=True, exist_ok=True)
    if binary.exists() and load_stamp(marker) == stamp:
        log(f"reusing cached 7-Zip {SEVENZIP_VERSION} build")
        if not build_log.exists():
            build_log.write_text("cached build reused; stamp matches\n")
    else:
        if src.exists():
            shutil.rmtree(src)
        extract_archive(archive, src)
        log(f"building 7-Zip {SEVENZIP_VERSION} ({mak})")
        out = run_cmd_checked(build_cmd, cwd=alone2, timeout=BUILD_TIMEOUT, what="7-Zip build")
        build_log.write_text(out)
        if not binary.exists():
            raise BenchError("7-Zip build finished but 7zz is missing")
        # The stamp lands only after a successful build, so a failed compile
        # can never poison the cache.
        marker.write_text(json.dumps(stamp, indent=2, sort_keys=True))
    return {
        "kind": "7-zip-source",
        "version": SEVENZIP_VERSION,
        "url": SEVENZIP_URLS[0],
        "mirrors": list(SEVENZIP_URLS),
        "sha256": SEVENZIP_SHA256,
        "mak": mak,
        "build_command": scrubber.cmd(build_cmd),
        "binary": binary,
        "build_log": build_log,
    }


# ---------------------------------------------------------------------------
# Benchmarks
# ---------------------------------------------------------------------------

def parse_coremark(text: str) -> dict:
    def num(pattern):
        m = re.search(pattern, text, re.MULTILINE)
        return float(m.group(1)) if m else None

    return {
        "score_coremark_line": num(r"^CoreMark 1\.0\s*:\s*([0-9.]+)"),
        "score_iterations_per_sec": num(r"Iterations/Sec\s*:\s*([0-9.]+)"),
        "seconds": num(r"Total time \(secs\)\s*:\s*([0-9.]+)"),
        "iterations": int(num(r"^Iterations\s*:\s*(\d+)") or 0),
        "contexts": int(num(r"^Parallel PThreads\s*:\s*(\d+)") or 0) or 1,
        "validated": "Correct operation validated" in text,
        "errors_detected": "Errors detected" in text,
    }


def run_coremark_once(binary: Path, contexts: int, iterations: int, cwd: Path, label: str):
    cmd = [binary, f"M{contexts}", *COREMARK_SEEDS, str(iterations)]
    log(f"CoreMark {label}: M{contexts} x {iterations} iterations")
    rc, out = run_cmd(cmd, cwd=cwd, timeout=RUN_TIMEOUT)
    if rc != 0:
        raise BenchError(f"CoreMark {label} exited rc={rc}:\n{out[-2000:]}")
    if re.search(r"ERROR!.*crc", out):
        raise BenchError(f"CoreMark {label} failed its result CRCs:\n{out[-2000:]}")
    parsed = parse_coremark(out)
    parsed["contexts"] = contexts
    parsed["command"] = [str(part) for part in cmd]
    parsed["returncode"] = rc
    return out, parsed


def run_coremark(binary: Path, contexts: int, iterations: int, cwd: Path, label: str):
    """Run CoreMark, scaling iterations up and retrying when the wall time
    slips under the 10 s validity floor on a noisy host. Anything else —
    unparseable output or a failed validation — fails immediately instead
    of burning retries."""
    for attempt in range(3):
        out, parsed = run_coremark_once(binary, contexts, iterations, cwd, label)
        seconds = parsed["seconds"]
        if seconds is None:
            raise BenchError(
                f"could not parse CoreMark {label} output (no timing line):\n{out[-2000:]}"
            )
        if seconds >= 10.0:
            break
        if attempt == 2:
            raise BenchError(
                f"CoreMark {label} stayed under the 10 s validity floor "
                f"({seconds:.2f} s) after scaled retries"
            )
        iterations = int(iterations * 12.0 / max(seconds, 0.1)) + 1
        log(
            f"CoreMark {label}: {seconds:.2f} s is under the floor; "
            f"retrying with {iterations} iterations"
        )
    if parsed["errors_detected"] or not parsed["validated"]:
        raise BenchError(f"CoreMark {label} failed validation:\n{out[-2000:]}")
    score = parsed["score_coremark_line"] or parsed["score_iterations_per_sec"]
    if score is None:
        raise BenchError(f"could not parse a CoreMark score:\n{out[-2000:]}")
    parsed["score"] = score
    return out, parsed


def calibrate_coremark(binary: Path, cwd: Path, forced):
    """Estimate a per-context iteration count for a ~13 s wall run from a
    sub-second probe; the measured run itself enforces the 10 s floor."""
    if forced:
        return {
            "iterations": forced,
            "probe_iterations": None,
            "probe_seconds": None,
            "probe_score": None,
        }
    probe_iterations = COREMARK_PROBE_ITERATIONS
    bumped_zero = False
    for _ in range(4):
        rc, out = run_cmd(
            [binary, "M1", *COREMARK_SEEDS, str(probe_iterations)],
            cwd=cwd,
            timeout=RUN_TIMEOUT,
        )
        if rc != 0:
            raise BenchError(f"CoreMark calibration run exited rc={rc}:\n{out[-2000:]}")
        probe = parse_coremark(out)
        secs = probe["seconds"]
        if secs is None:
            raise BenchError(
                f"could not parse the CoreMark calibration output:\n{out[-2000:]}"
            )
        log(f"CoreMark calibration: {probe_iterations} iterations -> {secs:.2f} s")
        if secs > 0.0:
            iterations = int(COREMARK_TARGET_SECONDS / secs * probe_iterations) + 1
            return {
                "iterations": iterations,
                "probe_iterations": probe_iterations,
                "probe_seconds": secs,
                "probe_score": probe["score_iterations_per_sec"],
            }
        if bumped_zero:
            break
        bumped_zero = True
        probe_iterations *= 10
    raise BenchError("could not measure a CoreMark calibration probe")


def parse_sevenzip(text: str) -> dict:
    version = None
    m = re.search(r"^7-Zip \([za]\)\s+(\S+)", text, re.MULTILINE)
    if m:
        version = m.group(1)

    def row_values(row_text):
        # Rows are "Avr: <speed> <usage> <r/u> <rating> | <speed> <usage> <r/u>
        # <rating>": the right half has no label token, so take the numeric
        # columns and ignore whatever label the left half carries.
        nums = []
        for token in row_text.split():
            try:
                nums.append(float(token))
            except ValueError:
                continue
        if len(nums) < 4:
            return None
        nums = nums[-4:]
        return {
            "speed_kibs": nums[0],
            "usage_percent": nums[1],
            "ru_mips": nums[2],
            "rating_mips": nums[3],
        }

    def avr_values(line):
        halves = line.split("|", 1)
        left = row_values(halves[0])
        right = row_values(halves[1]) if len(halves) > 1 else None
        return left, right

    result = {
        "tool_version": version,
        "hardware_threads": None,
        "benchmark_threads": None,
        "per_dict": [],
    }
    m = re.search(r"# CPU hardware threads:\s*(\d+)", text)
    if m:
        result["hardware_threads"] = int(m.group(1))
    m = re.search(r"# Benchmark threads:\s*(\d+)", text)
    if m:
        result["benchmark_threads"] = int(m.group(1))
    for line in text.splitlines():
        m = re.match(r"^(\d+):\s", line)
        if m:
            left, right = avr_values(line)
            if left and right:
                result["per_dict"].append({
                    "dict_mib": int(m.group(1)),
                    "compress": left,
                    "decompress": right,
                })
        elif line.startswith("Avr:"):
            left, right = avr_values(line)
            if left and right:
                result["compress"] = left
                result["decompress"] = right
        elif line.startswith("Tot:"):
            # "Tot: <usage> <r/u> <rating>" with no speed column and no split.
            tokens = line.split()
            try:
                if len(tokens) >= 4:
                    result["total"] = {
                        "usage_percent": float(tokens[1]),
                        "ru_mips": float(tokens[2]),
                        "rating_mips": float(tokens[3]),
                    }
            except ValueError:
                continue
    if "compress" not in result or "decompress" not in result:
        raise BenchError(f"could not parse 7-Zip Avr ratings:\n{text[-2000:]}")
    return result


def run_sevenzip(binary: Path, threads: int, cwd: Path, label: str):
    cmd = [binary, "b", f"-mmt{threads}"]
    log(f"7-Zip {label}: -mmt{threads}")
    rc, out = run_cmd(cmd, cwd=cwd, timeout=RUN_TIMEOUT)
    if rc != 0:
        raise BenchError(f"7-Zip {label} exited rc={rc}:\n{out[-2000:]}")
    parsed = parse_sevenzip(out)
    parsed["threads"] = threads
    parsed["command"] = [str(part) for part in cmd]
    parsed["returncode"] = rc
    if parsed.get("benchmark_threads") is None:
        raise BenchError(
            f"7-Zip {label} output has no '# Benchmark threads' line:\n{out[-2000:]}"
        )
    if parsed["benchmark_threads"] != threads:
        raise BenchError(
            f"7-Zip {label} asked for -mmt{threads} but used "
            f"{parsed['benchmark_threads']} benchmark threads"
        )
    return out, parsed


# ---------------------------------------------------------------------------
# Receipt
# ---------------------------------------------------------------------------

def write_json_atomic(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=str(path.parent), prefix=path.name, suffix=".tmp")
    try:
        with os.fdopen(fd, "w") as f:
            json.dump(payload, f, indent=2, sort_keys=True)
            f.write("\n")
        os.replace(tmp, path)
        os.chmod(path, 0o644)
    except BaseException:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise


def self_test() -> None:
    coremark_ok = """2K performance run parameters for coremark.
CoreMark Size    : 666
Total ticks      : 11001
Total time (secs): 11.001000
Iterations/Sec   : 20000.000000
Iterations       : 220000
Compiler version : Apple clang 15
Compiler flags   : -O2 -DMULTITHREAD=16 -DUSE_PTHREAD -pthread
Parallel PThreads : 1
seedcrc          : 0xe9f5
[0]crclist       : 0xe714
Correct operation validated. See README.md for run and reporting rules.
CoreMark 1.0 : 20000.000000 / Apple clang 15 / Heap / 1:PThreads
"""
    coremark_bad = """2K performance run parameters for coremark.
Total time (secs): 9.766000
Iterations/Sec   : 20479.213598
Errors detected
"""
    sevenzip_ok = """
7-Zip (z) 26.06 (a64) : Copyright (c) 1999-2026 Igor Pavlov : 2026-11-06
 64-bit locale=C.UTF-8 Threads:16 OPEN_MAX:524288

 mt1
1T CPU Freq (MHz):  3400
RAM size:  49562 MB (3G),  # CPU hardware threads:  16
RAM usage:    437 MB,  # Benchmark threads:      1

                       Compressing  |                  Decompressing
Dict     Speed Usage    R/U Rating  |      Speed Usage    R/U Rating
         KiB/s     %   MIPS   MIPS  |      KiB/s     %   MIPS   MIPS

22:       2936    88   3237   2857  |      44522    96   3965   3801
23:       1805    84   2202   1839  |      35979    86   3603   3114
----------------------------------  | ------------------------------
Avr:      2201    85   2683   2308  |      38755    89   3789   3375
Tot:              87   3236   2842
"""
    cm = parse_coremark(coremark_ok)
    assert cm["score_coremark_line"] == 20000.0, cm
    assert cm["validated"] and not cm["errors_detected"] and cm["seconds"] >= 10.0, cm
    bad = parse_coremark(coremark_bad)
    assert bad["errors_detected"] and not bad["validated"], bad
    sz = parse_sevenzip(sevenzip_ok)
    assert sz["tool_version"] == "26.06", sz
    assert sz["compress"]["rating_mips"] == 2308.0, sz
    assert sz["decompress"]["rating_mips"] == 3375.0, sz
    assert sz["total"]["rating_mips"] == 2842.0, sz
    assert sz["benchmark_threads"] == 1 and sz["hardware_threads"] == 16, sz
    assert len(sz["per_dict"]) == 2 and sz["per_dict"][0]["dict_mib"] == 22, sz
    print("cpu_bench self-test OK")


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        description="CoreMark + 7-Zip CPU benchmark with a JSON receipt."
    )
    parser.add_argument(
        "--output", metavar="PATH",
        help="receipt path (default benchmarks/results/cpu-<UTC>.json)",
    )
    parser.add_argument(
        "--threads", type=int, metavar="N",
        help="thread count for the all-core runs (default: all)",
    )
    parser.add_argument(
        "--coremark-iterations", type=int, metavar="N", default=None,
        help="fixed CoreMark iterations; default auto-calibrates past 10 s",
    )
    parser.add_argument(
        "--work-dir", metavar="PATH",
        help="cache for downloads, sources and builds (default <output dir>/work)",
    )
    parser.add_argument(
        "--clean", action="store_true",
        help="rebuild the pinned tools even if cached builds exist",
    )
    parser.add_argument(
        "--self-test", action="store_true",
        help="check the output parsers and exit",
    )
    parser.add_argument(
        "--version", action="version",
        version=f"cpu_bench {SCRIPT_VERSION} (schema {SCHEMA})",
    )
    args = parser.parse_args(argv)

    if args.self_test:
        self_test()
        return 0

    repo_root = Path(__file__).resolve().parents[1]
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")  # noqa: UP017 - datetime.UTC needs 3.11; macOS ships older python3
    if args.output:
        output = Path(args.output).resolve(strict=False)
    else:
        output = repo_root / "benchmarks" / "results" / f"cpu-{stamp}.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    work = (
        Path(args.work_dir).resolve(strict=False)
        if args.work_dir
        else output.parent / "work"
    )
    logs_dir = output.parent / "logs"
    logs_dir.mkdir(parents=True, exist_ok=True)
    if args.clean and work.exists():
        shutil.rmtree(work)

    scrubber = PathScrubber(repo_root, work, output.parent)

    receipt = {
        "schema": SCHEMA,
        "script_version": SCRIPT_VERSION,
        "generated_at_utc": stamp,
        "host": "redacted",
        "source": git_info(repo_root),
        "script": {
            "path": scrubber.token(Path(__file__).resolve()),
            "sha256": sha256_file(Path(__file__).resolve()),
        },
        "chip": chip_info(),
        "cpu_threads": None,
        "memory_bytes": memory_bytes(),
        "os": os_info(),
        "toolchain": toolchain_info(),
        "power_source": power_source(),
        "procedure": {
            "order": [
                "coremark_1core",
                "coremark_all_core",
                "sevenzip_1thread",
                "sevenzip_all_threads",
            ],
            "cooldown_seconds": COOLDOWN_SECONDS,
            "coremark_seeds": list(COREMARK_SEEDS),
            "coremark_timing": "CLOCK_REALTIME wall time (posix port default)",
            "thermal_note": (
                "single pass on a quiet machine; benchmarks run back to back with a "
                f"{COOLDOWN_SECONDS:g} s idle gap; no fan or power control; compare only "
                "runs in comparable thermal and power states"
            ),
        },
        "calibration": {},
        "tools": {},
        "results": {},
        "status": "running",
    }

    def finish(code: int) -> int:
        write_json_atomic(output, receipt)
        try:
            write_json_atomic(output.parent / "latest.json", receipt)
        except OSError:
            pass
        log(f"receipt: {output}")
        return code

    try:
        threads_total = args.threads or cpu_threads()
        if threads_total < 1:
            raise BenchError("--threads must be >= 1")
        missing = [tool for tool in ("make", "cc") if shutil.which(tool) is None]
        if missing:
            raise BenchError(
                "required build tools not found: "
                + ", ".join(missing)
                + " (on macOS these come with the Xcode Command Line Tools)"
            )
        make_banner = receipt["toolchain"].get("make") or ""
        if "GNU Make" not in make_banner:
            # The pinned makefiles are GNU-make makefiles; macOS ships GNU
            # make 3.81 as /usr/bin/make, so the banner check is a cheap
            # guard against a non-GNU make earlier on PATH.
            raise BenchError(
                f"make is not GNU Make (banner: {make_banner!r}); "
                "the pinned CoreMark and 7-Zip makefiles need GNU make"
            )
        receipt["cpu_threads"] = threads_total

        coremark = ensure_coremark(work, threads_total, receipt["toolchain"], scrubber)
        coremark_info = {k: v for k, v in coremark.items() if k != "binary"}
        coremark_info["build_log"] = scrubber.token(coremark["build_log"])
        receipt["tools"]["coremark"] = coremark_info

        log("calibrating CoreMark iterations (single core)")
        calib = calibrate_coremark(
            coremark["binary"], coremark["binary"].parent, args.coremark_iterations
        )
        receipt["calibration"] = calib
        iterations = calib["iterations"]

        receipt["results"] = {
            "coremark": {"iterations_per_context": iterations},
            "sevenzip": {},
        }
        steps = [
            ("coremark", "single_core", 1, "coremark-1core.log"),
            ("coremark", "all_core", threads_total, "coremark-allcore.log"),
            ("sevenzip", "single_thread", 1, "7zip-1thread.log"),
            ("sevenzip", "all_threads", threads_total, "7zip-allthreads.log"),
        ]
        sevenzip = None
        for index, (tool, key, contexts, log_name) in enumerate(steps):
            if index:
                log(f"cooldown {COOLDOWN_SECONDS:g} s")
                time.sleep(COOLDOWN_SECONDS)
            if tool == "coremark":
                raw, parsed = run_coremark(
                    coremark["binary"], contexts, iterations,
                    coremark["binary"].parent, key,
                )
                entry = dict(parsed)
                entry["command"] = scrubber.cmd(entry["command"])
                receipt["results"]["coremark"][key] = entry
                log(f"CoreMark {key}: {entry['score']:.2f}")
            else:
                if sevenzip is None:
                    sevenzip = ensure_7zip(work, receipt["toolchain"], scrubber)
                    sevenzip_info = {k: v for k, v in sevenzip.items() if k != "binary"}
                    sevenzip_info["build_log"] = scrubber.token(sevenzip["build_log"])
                    receipt["tools"]["sevenzip"] = sevenzip_info
                raw, parsed = run_sevenzip(sevenzip["binary"], contexts, work, key)
                entry = dict(parsed)
                entry["command"] = scrubber.cmd(entry["command"])
                receipt["results"]["sevenzip"][key] = entry
                log(
                    f"7-Zip {key}: compress {entry['compress']['rating_mips']:.0f} MIPS, "
                    f"decompress {entry['decompress']['rating_mips']:.0f} MIPS"
                )
            log_path = logs_dir / log_name
            log_path.write_text(raw)
            entry["log"] = scrubber.token(log_path)

        receipt["status"] = "ok"
        return finish(0)
    except BenchError as exc:
        receipt["status"] = "failed"
        receipt["error"] = scrubber.text(str(exc))
        log(f"FAILED: {exc}")
        return finish(1)
    except Exception as exc:  # noqa: BLE001 - a failed receipt beats a bare traceback
        receipt["status"] = "failed"
        receipt["error"] = scrubber.text(f"unexpected {type(exc).__name__}: {exc}")
        log(f"FAILED: unexpected {type(exc).__name__}: {exc}")
        return finish(1)


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except BenchError as exc:
        print(f"cpu_bench: {exc}", file=sys.stderr)
        raise SystemExit(1)
