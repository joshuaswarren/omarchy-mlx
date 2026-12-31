#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.12"
# dependencies = ["playwright==1.66.1", "psutil==7.2.2"]
# ///
"""Run Speedometer 3.0 and JetStream 2.0 on an idle M5 Max (macOS or Linux).

    uv run benchmarks/par-m5/web.py --out .work/web-01

Requires uv and Chrome's system libraries. The first run downloads the pinned
browser and suites. To reuse the caches without network access, run:

    uv run --offline benchmarks/par-m5/web.py --offline --out .work/web-02

Use AC and a cool, idle machine. Power and load are recorded, not adjusted.
Use --smoke to test the same full workloads on other hardware; both receipts
are then marked as smoke tests. Each suite runs once in a fresh headless
browser. Writes speedometer.json and jetstream.json in a new directory and
prints both receipts as one JSON array. These versions are distinct from the
Mac Lab 3.1/2.2 Web parity row; do not mix their scores.
"""

import argparse
import datetime as dt
import fcntl
import functools
import hashlib
import http.server
import json
import math
import platform
import subprocess
import sys
import tarfile
import tempfile
import threading
import time
from contextlib import contextmanager
from importlib.metadata import version
from pathlib import Path
from typing import ClassVar, NamedTuple

import maclab

VIEWPORT = {"width": 1920, "height": 1080}
DPR = 2
GPU_LOCK = Path("/tmp/m1-gpu.lock")


class Suite(NamedTuple):
    version: str
    commit: str
    sha256: str
    size: int


# WebKit/Speedometer release/3.0 and WebKit/JetStream JetStream2.0 include
# the built workloads. No npm rebuild or dependence on the current live site.
SUITES = {
    "Speedometer": Suite(
        "3.0", "8d67f28d0281ac4330f283495b7f48286654ad7d",
        "0af9cc3a7101fb98a886a758b897ee18c94b51a18e04278160a0cb1313253166", 12356149,
    ),
    "JetStream": Suite(
        "2.0", "60cdba17bef0dcdb3fca2263e3916c3c45bfb7c2",
        "856ff5a9e5c27f411e1901a83c2a05f07e546c9604d90fe17783434bef71a190", 12344609,
    ),
}


def prepare(work, offline):
    roots = {}
    for name, suite in SUITES.items():
        url = f"https://codeload.github.com/WebKit/{name}/tar.gz/{suite.commit}"
        archive = maclab.fetch(Path.home() / ".cache/par-m5", offline, name, url, suite.sha256, suite.size)
        with tarfile.open(archive, "r:gz") as tar:
            tar.extractall(work, filter="data")
        roots[name] = Path(work) / f"{name}-{suite.commit}"
    return roots


class Server(http.server.ThreadingHTTPServer):
    # Speedometer requests many ES modules in a burst.
    request_queue_size = 128


class Handler(http.server.SimpleHTTPRequestHandler):
    extensions_map: ClassVar = {".mjs": "text/javascript", ".wasm": "application/wasm"}

    def log_message(self, *args):
        pass


@contextmanager
def serve(root):
    handler = functools.partial(Handler, directory=str(root))
    with Server(("127.0.0.1", 0), handler) as server:
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            yield f"http://127.0.0.1:{server.server_port}/index.html"
        finally:
            server.shutdown()
            thread.join()


def measure(page, name, url):
    """Wait for the official final summary, then read the unrounded score."""
    page.goto(url)
    if name == "Speedometer":
        page.locator("#home .start-tests-button").click()
        page.locator('[data-visible-section="summary"] #result-number').wait_for(timeout=900_000)
        score, samples = page.evaluate("[benchmarkClient.metrics.Score.mean, benchmarkClient.metrics.Score.values]")
        expected = 10  # default iterations
    else:
        page.locator("#status a.button").click()
        page.locator("#result-summary.done .score").wait_for(timeout=1_200_000)
        score, samples = page.evaluate("""() => {
            const scores = JetStream.benchmarks.map(b => b.score);
            return [geomean(scores), scores];
        }""")
        expected = 64  # all JS and WebAssembly tests, including workers
    count = len(samples) if isinstance(samples, list) else 0
    if count != expected:
        raise ValueError(f"{name}: expected {expected} scores, got {count}")
    if not all(type(v) in (float, int) and math.isfinite(v) and v > 0 for v in [score, *samples]):
        raise ValueError(f"{name}: invalid score")
    return score, samples


def conditions():
    import psutil

    battery = psutil.sensors_battery()
    backlight = None
    for panel in Path("/sys/class/backlight").glob("*"):
        try:
            maximum = int((panel / "max_brightness").read_text())
            backlight = round(100 * int((panel / "brightness").read_text()) / maximum)
            break
        except (OSError, ValueError, ZeroDivisionError):
            continue
    return {
        "on_ac": battery.power_plugged if battery else None,
        "cpu_busy_percent": psutil.cpu_percent(interval=3),
        "backlight_percent": backlight,
    }


def provenance(offline, smoke):
    script = Path(__file__).resolve()
    git = subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=script.parent, capture_output=True, text=True, timeout=10, check=False
    )
    model = Path("/proc/device-tree/model")
    if platform.system() == "Darwin":
        chip = subprocess.check_output(["sysctl", "-n", "machdep.cpu.brand_string"], text=True, timeout=10).strip()
    else:
        chip = model.read_text().rstrip("\0") if model.is_file() else platform.machine()
    if not smoke and (platform.machine() not in {"arm64", "aarch64"} or "M5 Max" not in chip):
        raise ValueError("requires Apple M5 Max; use --smoke to test the harness on another machine")
    command = "uv run --offline benchmarks/par-m5/web.py --offline" if offline else "uv run benchmarks/par-m5/web.py"
    return {
        "source": git.stdout.strip() or None,
        "script_sha256": hashlib.sha256(script.read_bytes()).hexdigest(),
        "command": command + (" --smoke" if smoke else "") + " --out <output>",
        "smoke_test": smoke,
        "playwright": version("playwright"),
        "platform": platform.system(), "kernel": platform.release(), "arch": platform.machine(), "chip": chip,
        "headless": True, "viewport": VIEWPORT, "device_scale_factor": DPR,
        "procedure": "one full default run per fresh profile, Speedometer then JetStream, no thermal control",
    }


def capture(chromium, root, name, info):
    suite = SUITES[name]
    print(f"Running {name} {suite.version} ...", file=sys.stderr)
    before = conditions()
    with serve(root) as url, chromium.launch(channel="chromium", headless=True, args=["--enable-gpu"]) as browser:
        page = browser.new_page(viewport=VIEWPORT, device_scale_factor=DPR)
        renderer = page.evaluate("""() => {
            const gl = document.createElement('canvas').getContext('webgl');
            const ext = gl?.getExtension('WEBGL_debug_renderer_info');
            return ext ? gl.getParameter(ext.UNMASKED_RENDERER_WEBGL) : null;
        }""")
        started = dt.datetime.now(dt.UTC).isoformat()
        start = time.monotonic()
        score, samples = measure(page, name, url)
        return {
            **info, "conditions_before": before, "benchmark": name, "version": suite.version,
            "suite_commit": suite.commit, "archive_sha256": suite.sha256,
            "browser": "Chromium", "browser_version": browser.version, "renderer": renderer,
            "started_utc": started, "elapsed_seconds": round(time.monotonic() - start, 3),
            "score": score, "unit": "score",
            "iteration_scores" if name == "Speedometer" else "subtest_scores": samples,
        }


def run(offline, smoke):
    info = provenance(offline, smoke)
    from playwright.sync_api import Error, sync_playwright

    if not offline:
        subprocess.run(
            [sys.executable, "-m", "playwright", "install", "--no-shell", "--no-remove", "--no-progress", "chromium"],
            check=True, stdout=sys.stderr, timeout=300,
        )
    with tempfile.TemporaryDirectory() as work:
        roots = prepare(work, offline)
        with GPU_LOCK.open("a") as lock:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError as exc:
                raise ValueError("another benchmark holds the GPU lock") from exc
            try:
                with sync_playwright() as playwright:
                    return [capture(playwright.chromium, root, name, info) for name, root in roots.items()]
            except Error as exc:
                raise ValueError(f"browser failed: {exc}") from exc


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, help="new receipt directory (default: .work/par-m5-web/<UTC timestamp>)")
    parser.add_argument("--offline", action="store_true", help="use previously downloaded browser and suites")
    parser.add_argument("--smoke", action="store_true", help="allow other hardware, mark both receipts as smoke tests")
    args = parser.parse_args(argv)
    out = args.out or Path(".work/par-m5-web") / dt.datetime.now(dt.UTC).strftime("%Y%m%dT%H%M%SZ")
    if out.exists():
        raise ValueError("--out must be a new directory")

    # Check the destination before starting Chromium. Publish both files in
    # one same-filesystem rename, never a partial pair on write failure.
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out.parent, prefix=".web-") as staging:
        receipts = run(args.offline, args.smoke)
        for row in receipts:
            path = Path(staging) / (row["benchmark"].lower() + ".json")
            path.write_text(json.dumps(row, indent=2, allow_nan=False) + "\n")
        Path(staging).rename(out)
    print(f"Receipts: {out}", file=sys.stderr)
    print(json.dumps(receipts, allow_nan=False))


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, subprocess.SubprocessError, tarfile.TarError) as exc:
        sys.exit(f"web: {exc}")
