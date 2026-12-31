#!/usr/bin/env python3
"""Measure 4, 8 and 16 agent slots on a two-eGPU pool against each card alone.

Stack: llama.cpp, one server per card.

  card ``b60``     Vulkan build, ``VK_ICD_FILENAMES`` pinned to the Intel ICD and
                   ``--device Vulkan0`` so the row can never land on another device.
  card ``nvidia``  CUDA build, with every Vulkan variable unset.

The two cards are different models and run different llama.cpp backends, so the
pooled arm splits the slots in proportion to the rates the two cards just reached
alone at the same slot count: an even split makes every wave wait for the slower
card. Scaling is reported against the faster single card.

The harness owns its servers and never takes a GPU lock; the caller reserves the
cards (a GPU queue turn on hosts that have one) and passes the binaries and model.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import socket
import statistics
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path

LEVELS = (4, 8, 16)
TOKENS = 64
REPEATS = 3
WARMUP_TOKENS = 8
CONTEXT_PER_SLOT = 1024
START_MAX_C = 50.0
COOL_TIMEOUT_S = 600.0
SAMPLE_HZ = 2.0
REQUEST_TIMEOUT_S = 900.0
B60_PCI = "0001:05:00.0"
NVIDIA_PCI = "0001:09:00.0"


# --------------------------------------------------------------------------- #
# pure helpers (covered by tests/test_bench_egpu_pair_llama.py)
# --------------------------------------------------------------------------- #
def split_shares(slots: int, rates: list[float]) -> list[int]:
    """Split ``slots`` across cards in proportion to ``rates``, at least one each."""
    if len(rates) != 2:
        raise ValueError("split_shares expects exactly two rates")
    if slots < 2:
        raise ValueError("a pool needs at least two slots")
    if any(rate <= 0 for rate in rates):
        raise ValueError("rates must be positive")
    total = sum(rates)
    first = max(1, min(slots - 1, round(slots * rates[0] / total)))
    return [first, slots - first]


def wave_aggregate(rows: list[dict], wall_ns: int) -> float:
    """Completion tokens over the wall time of the wave, so the slow card counts."""
    if wall_ns <= 0:
        raise ValueError("invalid wall time")
    return sum(row["tokens"] for row in rows) * 1e9 / wall_ns


def per_slot_rates(rows: list[dict]) -> list[float]:
    return [row["tokens"] / (row["wall_ns"] / 1e9) for row in rows if row["wall_ns"] > 0]


def peak(samples: list[dict], key: str) -> float | None:
    values = [s[key] for s in samples if key in s and s[key] is not None]
    return max(values) if values else None


def median(values: list[float]) -> float:
    if not values:
        raise ValueError("no values")
    return statistics.median(values)


# --------------------------------------------------------------------------- #
# cards and servers
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class Card:
    name: str
    pci: str
    binary: Path
    port: int
    device_args: tuple[str, ...] = ()
    env: dict = field(default_factory=dict)
    unset: tuple[str, ...] = ()


def cards_from_args(args) -> list[Card]:
    b60 = Card(
        name="b60",
        pci=B60_PCI,
        binary=Path(args.vulkan_binary),
        port=args.base_port,
        device_args=("--device", "Vulkan0"),
        env={
            "VK_ICD_FILENAMES": args.intel_icd,
            "VK_DRIVER_FILES": args.intel_icd,
            "LD_LIBRARY_PATH": str(Path(args.vulkan_binary).parent),
        },
        unset=("GGML_VK_VISIBLE_DEVICES",),
    )
    nvidia = Card(
        name="nvidia",
        pci=NVIDIA_PCI,
        binary=Path(args.cuda_binary),
        port=args.base_port + 1,
        device_args=(),
        env={"LD_LIBRARY_PATH": str(Path(args.cuda_binary).parent)},
        unset=(
            "VK_ICD_FILENAMES",
            "VK_DRIVER_FILES",
            "GGML_VK_VISIBLE_DEVICES",
            "__EGL_VENDOR_LIBRARY_FILENAMES",
        ),
    )
    return [b60, nvidia]


def server_command(card: Card, model: str, slots: int) -> list[str]:
    return [
        str(card.binary),
        "-m", model,
        "--host", "127.0.0.1",
        "--port", str(card.port),
        "--alias", f"g29-{card.name}",
        "-np", str(slots),
        "-c", str(CONTEXT_PER_SLOT * slots),
        "-ngl", "99",
        *card.device_args,
    ]


class Server:
    def __init__(self, card: Card, model: str, slots: int, log: Path):
        self.card = card
        self.slots = slots
        self.argv = server_command(card, model, slots)
        env = dict(os.environ)
        for key in card.unset:
            env.pop(key, None)
        env.update(card.env)
        self.log = log.open("w")
        self.proc = subprocess.Popen(
            self.argv, stdout=self.log, stderr=subprocess.STDOUT, env=env, start_new_session=True
        )

    @property
    def url(self) -> str:
        return f"http://127.0.0.1:{self.card.port}"

    def wait_ready(self, timeout: float = 900.0) -> None:
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            if self.proc.poll() is not None:
                raise RuntimeError(f"{self.card.name} server exited {self.proc.returncode}")
            try:
                with urllib.request.urlopen(self.url + "/health", timeout=5) as resp:
                    if resp.status == 200:
                        return
            except (urllib.error.URLError, TimeoutError, OSError):
                pass
            time.sleep(2)
        raise TimeoutError(f"{self.card.name} server did not become healthy")

    def stop(self) -> None:
        if self.proc.poll() is None:
            self.proc.terminate()
            try:
                self.proc.wait(timeout=30)
            except subprocess.TimeoutExpired:
                self.proc.kill()
                self.proc.wait(timeout=30)
        self.log.close()


def post_completion(url: str, prompt: str, tokens: int) -> dict:
    body = json.dumps(
        {
            "prompt": prompt,
            "n_predict": tokens,
            "temperature": 0.0,
            "top_k": 1,
            "stream": False,
            "cache_prompt": False,
        }
    ).encode()
    request = urllib.request.Request(
        url + "/completion", data=body, headers={"Content-Type": "application/json"}, method="POST"
    )
    with urllib.request.urlopen(request, timeout=REQUEST_TIMEOUT_S) as response:
        return json.loads(response.read().decode())


def fire(targets: list[tuple[str, int]], prompt: str, tokens: int) -> tuple[int, list[dict]]:
    """One wave: ``targets`` is [(url, slots), ...]. Returns wall_ns and slot rows."""
    jobs: list[tuple[int, str]] = []
    index = 0
    for url, count in targets:
        for _ in range(count):
            jobs.append((index, url))
            index += 1
    rows: list[dict] = [None] * len(jobs)  # type: ignore[list-item]

    def worker(slot: int, url: str) -> None:
        start = time.monotonic_ns()
        payload = post_completion(url, prompt, tokens)
        wall = time.monotonic_ns() - start
        timings = payload.get("timings") or {}
        generated = payload.get("tokens_predicted") or timings.get("predicted_n") or 0
        rows[slot] = {
            "slot": slot,
            "endpoint": url,
            "wall_ns": wall,
            "tokens": generated,
            "tokens_evaluated": payload.get("tokens_evaluated"),
            "server_predicted_per_second": timings.get("predicted_per_second"),
            "content_sha16": hashlib.sha256((payload.get("content") or "").encode()).hexdigest()[:16],
        }

    threads = [threading.Thread(target=worker, args=job) for job in jobs]
    wave_start = time.monotonic_ns()
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    wall_ns = time.monotonic_ns() - wave_start
    return wall_ns, rows


# --------------------------------------------------------------------------- #
# thermals
# --------------------------------------------------------------------------- #
def read_int(path: Path) -> int | None:
    try:
        return int(path.read_text().strip())
    except (OSError, ValueError):
        return None


def find_hwmon(pci: str) -> Path | None:
    for card in sorted(Path("/sys/class/drm").glob("card[0-9]*")):
        try:
            resolved = (card / "device").resolve()
        except OSError:
            continue
        if not str(resolved).endswith(pci):
            continue
        for hwmon in sorted((card / "device" / "hwmon").glob("hwmon*")):
            return hwmon
    return None


class Thermals:
    """Samples both cards; NVIDIA through nvidia-smi, the B60 through its xe hwmon."""

    def __init__(self, hz: float = SAMPLE_HZ):
        self.interval = 1.0 / hz
        self.hwmon = find_hwmon(B60_PCI)
        self.samples: list[dict] = []
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    def sample(self) -> dict:
        row: dict = {"t": time.time()}
        try:
            out = subprocess.run(
                [
                    "nvidia-smi",
                    "--query-gpu=temperature.gpu,power.draw,utilization.gpu",
                    "--format=csv,noheader,nounits",
                ],
                capture_output=True, text=True, timeout=5,
            ).stdout.strip()
            if out:
                temp, power, util = (part.strip() for part in out.split(","))
                row["nvidia_temp_c"] = float(temp)
                row["nvidia_power_w"] = float(power)
                row["nvidia_util_pct"] = float(util)
        except (OSError, ValueError, subprocess.SubprocessError):
            pass
        if self.hwmon:
            for key, name in (("b60_pkg_c", "temp2_input"), ("b60_vram_c", "temp3_input")):
                value = read_int(self.hwmon / name)
                if value is not None:
                    row[key] = value / 1000.0
            for key, name in (("b60_energy1_uj", "energy1_input"), ("b60_energy2_uj", "energy2_input")):
                value = read_int(self.hwmon / name)
                if value is not None:
                    row[key] = value
        return row

    def start(self) -> None:
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def _run(self) -> None:
        while not self._stop.is_set():
            self.samples.append(self.sample())
            self._stop.wait(self.interval)

    def stop(self) -> None:
        self._stop.set()
        if self._thread:
            self._thread.join(timeout=5)

    def window(self, start: float, end: float) -> list[dict]:
        return [s for s in self.samples if start <= s["t"] <= end]


def window_peaks(samples: list[dict]) -> dict:
    out = {}
    for key in ("nvidia_temp_c", "nvidia_power_w", "b60_pkg_c", "b60_vram_c"):
        value = peak(samples, key)
        if value is not None:
            out[key] = value
    for key in ("b60_energy1_uj", "b60_energy2_uj"):
        values = [s[key] for s in samples if key in s]
        if len(values) >= 2:
            span = samples[-1]["t"] - samples[0]["t"]
            if span > 0:
                out[key.replace("_uj", "_avg_w")] = (values[-1] - values[0]) / 1e6 / span
    return out


# --------------------------------------------------------------------------- #
# provenance
# --------------------------------------------------------------------------- #
def command_output(argv: list[str], timeout: float = 30.0) -> str:
    try:
        return subprocess.run(argv, capture_output=True, text=True, timeout=timeout).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return ""


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def card_identity(card: Card) -> dict:
    info = {
        "name": card.name,
        "pci": card.pci,
        "port": card.port,
        "binary": str(card.binary),
        "device_args": list(card.device_args),
        "env": dict(card.env),
        "unset": list(card.unset),
    }
    lspci = command_output(["lspci", "-D"])
    info["lspci"] = next((line for line in lspci.splitlines() if card.pci in line), "")
    if card.name == "nvidia":
        info["nvidia_smi"] = command_output(
            ["nvidia-smi", "--query-gpu=name,driver_version,memory.total", "--format=csv,noheader"]
        )
        info["kernel_module"] = command_output(["cat", "/proc/driver/nvidia/version"])
    else:
        summary = command_output(["vulkaninfo", "--summary"], timeout=60)
        info["icd"] = card.env.get("VK_ICD_FILENAMES", "")
        info["vulkan_device"] = next(
            (line.strip() for line in summary.splitlines() if "deviceName" in line), ""
        )
        info["vulkan_driver"] = next(
            (line.strip() for line in summary.splitlines() if "driverName" in line), ""
        )
    return info


# --------------------------------------------------------------------------- #
# run
# --------------------------------------------------------------------------- #
def require_exclusive(cards: list[Card], allow_busy: bool) -> None:
    """Refuse to measure a card another process already holds."""
    if allow_busy:
        return
    apps = command_output(
        ["nvidia-smi", "--query-compute-apps=pid,used_memory,process_name", "--format=csv,noheader"]
    )
    if apps:
        raise RuntimeError("the NVIDIA card already has a workload: " + apps.replace("\n", "; "))
    for card in cards:
        with socket.socket() as probe:
            probe.settimeout(2)
            if probe.connect_ex(("127.0.0.1", card.port)) == 0:
                raise RuntimeError(f"port {card.port} is already serving; refusing to reuse it")


def cool_down(thermals: Thermals, cards: list[Card], timeout: float = COOL_TIMEOUT_S) -> dict:
    deadline = time.monotonic() + timeout
    while True:
        row = thermals.sample()
        readings = {}
        for card in cards:
            key = "nvidia_temp_c" if card.name == "nvidia" else "b60_pkg_c"
            if key in row:
                readings[card.name] = row[key]
        if readings and all(value <= START_MAX_C for value in readings.values()):
            return readings
        if time.monotonic() >= deadline:
            raise TimeoutError(f"cards did not cool to {START_MAX_C} C: {readings}")
        time.sleep(5)


def measure_arm(
    name: str,
    cards: list[Card],
    slots: int,
    shares: list[int],
    model: str,
    prompt: str,
    outdir: Path,
    thermals: Thermals,
    rounds: int,
) -> dict:
    started = cool_down(thermals, cards)
    arm_start = time.time()
    servers = [
        Server(card, model, share, outdir / f"server-{name}-{card.name}-n{slots}.log")
        for card, share in zip(cards, shares, strict=True)
    ]
    argv = {card.name: server.argv for card, server in zip(cards, servers, strict=True)}
    try:
        for server in servers:
            server.wait_ready()
        for server in servers:
            post_completion(server.url, prompt, WARMUP_TOKENS)
        waves = []
        for round_index in range(rounds):
            window_start = time.time()
            wall_ns, rows = fire(
                [(server.url, share) for server, share in zip(servers, shares, strict=True)],
                prompt,
                TOKENS,
            )
            window_end = time.time()
            waves.append(
                {
                    "round": round_index,
                    "wall_ns": wall_ns,
                    "slots": rows,
                    "aggregate_tok_s": wave_aggregate(rows, wall_ns),
                    "thermal": window_peaks(thermals.window(window_start, window_end)),
                }
            )
    finally:
        for server in servers:
            server.stop()
    return {
        "name": name,
        "level": slots,
        "shares": dict(zip([card.name for card in cards], shares, strict=True)),
        "start_c": started,
        "rounds": waves,
        "argv": argv,
        "window": [arm_start, time.time()],
        "thermal": window_peaks(thermals.window(arm_start, time.time())),
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True, help="GGUF path")
    parser.add_argument("--prompt-file", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--vulkan-binary", required=True)
    parser.add_argument("--cuda-binary", required=True)
    parser.add_argument("--intel-icd", default="/usr/share/vulkan/icd.d/intel_icd.json")
    parser.add_argument("--base-port", type=int, default=18060)
    parser.add_argument("--rounds", type=int, default=REPEATS)
    parser.add_argument("--levels", default=",".join(str(level) for level in LEVELS))
    parser.add_argument("--source-commit", required=True)
    parser.add_argument("--outdir", default=".")
    parser.add_argument("--allow-busy", action="store_true", help="measure a card another process holds")
    args = parser.parse_args()

    levels = [int(level) for level in args.levels.split(",") if level.strip()]
    cards = cards_from_args(args)
    prompt = Path(args.prompt_file).read_text()
    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    model = args.model
    started_utc = datetime.now(UTC).isoformat()

    require_exclusive(cards, args.allow_busy)

    thermals = Thermals()
    thermals.start()
    arms: list[dict] = []
    try:
        for level in levels:
            singles = {}
            for card in cards:
                arm = measure_arm(
                    card.name, [card], level, [level], model, prompt, outdir, thermals, args.rounds
                )
                arms.append(arm)
                singles[card.name] = median([wave["aggregate_tok_s"] for wave in arm["rounds"]])
            shares = split_shares(level, [singles[card.name] for card in cards])
            arms.append(
                measure_arm("pool", cards, level, shares, model, prompt, outdir, thermals, args.rounds)
            )
    finally:
        thermals.stop()

    receipt = {
        "schema": "egpu-pair-llama-v1",
        "source_commit": args.source_commit,
        "started_utc": started_utc,
        "kernel": os.uname().release,
        "command": " ".join(sys.argv),
        "levels": levels,
        "tokens": TOKENS,
        "repeats": args.rounds,
        "context_per_slot": CONTEXT_PER_SLOT,
        "model": {"path": model, "sha256": sha256_file(Path(model))},
        "prompt": {"sha256": hashlib.sha256(prompt.encode()).hexdigest(), "text": prompt},
        "cards": [card_identity(card) for card in cards],
        "arms": arms,
        "thermal_samples": thermals.samples,
    }
    Path(args.output).write_text(json.dumps(receipt, indent=2) + "\n")
    print(f"wrote {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
