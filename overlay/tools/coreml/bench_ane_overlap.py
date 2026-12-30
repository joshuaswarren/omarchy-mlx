#!/usr/bin/env python3
# Copyright © 2026 Joshua Warren / mlx-omarchy contributors.
# SPDX-License-Identifier: MIT
"""GPU+ANE overlap benchmark for the island Parakeet encoder.

Runs encoder passes through ``EncoderRunner`` + ``AneIsland`` while a
sampler thread reads the AGX/ANE ``busy_ns`` driver counters, then
decomposes each pass into wall / ANE exec / marshal / pack-back and the
per-engine busy share of the window. ``--arms`` interleaves placement
arms in one process for a matched ABBA comparison; ``hidden_sha256``
per pass is the parity record (identical across ANE island arms, and
distinct from the all-GPU arm, which runs different kernels).

Hardware note: the counters come from ``/sys/class/drm/card*/device/
agx_stats`` and ``/sys/class/accel/accel*/device/ane_stats``; on kernels
whose ANE driver does not export ``busy_ns`` the ANE share reads as
missing rather than zero.

Example (installed runtime on an Apple-Silicon Linux host):

    python3 bench_ane_overlap.py \
        --source ~/.cache/mlx-omarchy/parakeet-reference/*/*/encoder-source/* \
        --capture ~/.cache/mlx-omarchy/parakeet-reference/*/* \
        --bundles /usr/share/mlx-omarchy/parakeet-1/bundles \
        --worker /usr/lib/omarchy-mlx/venv/lib/python3.*/site-packages/mlx/bin/mlx-omarchy-ane-worker \
        --libane /usr/share/mlx-omarchy/parakeet-1/libane/libane-strict.so \
        --pin /usr/share/mlx-omarchy/parakeet-1/parakeet-runtime-pin.json \
        --arms AC,GPU,AC,GPU --passes 4 --warmup 2 --out overlap.json
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import tempfile
import threading
import time
from pathlib import Path

import numpy as np

_TOOLS_DIR = Path(__file__).resolve().parent.parent
for _entry in (str(_TOOLS_DIR), str(Path(__file__).resolve().parent)):
    if _entry not in sys.path:
        sys.path.insert(0, _entry)


def _first_glob(pattern: str) -> str | None:
    matches = sorted(Path("/").glob(pattern.lstrip("/")))
    return str(matches[0]) if matches else None


def _engine_stat_paths() -> tuple[str | None, str | None]:
    agx = _first_glob("sys/class/drm/card*/device/agx_stats")
    ane = _first_glob("sys/class/accel/accel*/device/ane_stats")
    return agx, ane


def _read_kv(path: str | None) -> dict[str, int]:
    out: dict[str, int] = {}
    if not path:
        return out
    try:
        for line in Path(path).read_text().splitlines():
            key, _, value = line.partition(" ")
            if value.strip().lstrip("-").isdigit():
                out[key] = int(value)
    except OSError:
        pass
    return out


class EngineSampler:
    """Samples cumulative ``busy_ns`` counters; overlap is the share of
    the window where both engines were simultaneously busy."""

    def __init__(self, agx_path: str | None, ane_path: str | None,
                 period: float = 0.004):
        self.agx_path = agx_path
        self.ane_path = ane_path
        self.period = period
        self.samples: list[tuple[int, int | None, int | None]] = []
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    def _loop(self) -> None:
        while not self._stop.is_set():
            agx = _read_kv(self.agx_path).get("busy_ns")
            ane = _read_kv(self.ane_path).get("busy_ns")
            self.samples.append((time.monotonic_ns(), agx, ane))
            self._stop.wait(self.period)

    def __enter__(self) -> "EngineSampler":
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()
        return self

    def __exit__(self, *exc) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=2)

    @staticmethod
    def _window(samples, t0_ns: int, t1_ns: int):
        pts = [s for s in samples if t0_ns <= s[0] <= t1_ns]
        if len(pts) < 2:
            return None
        return pts

    def engine_busy(self, t0_ns: int, t1_ns: int) -> dict:
        pts = self._window(self.samples, t0_ns, t1_ns)
        if pts is None:
            return {}
        (_, ga, na), (_, gb, nb) = pts[0], pts[-1]
        out: dict[str, float] = {}
        if ga is not None and gb is not None:
            out["gpu_busy_s"] = round(max(gb - ga, 0) / 1e9, 4)
        if na is not None and nb is not None:
            out["ane_busy_s"] = round(max(nb - na, 0) / 1e9, 4)
        out["span_s"] = round((pts[-1][0] - pts[0][0]) / 1e9, 4)
        return out

    def overlap_frac(self, t0_ns: int, t1_ns: int) -> float | None:
        pts = self._window(self.samples, t0_ns, t1_ns)
        if pts is None:
            return None
        both = 0.0
        measured = 0.0
        for (ta, ga, na), (tb, gb, nb) in zip(pts, pts[1:]):
            dt = (tb - ta) / 1e9
            if dt <= 0:
                continue
            if None in (ga, na, gb, nb):
                continue
            measured += dt
            gf = max((gb - ga) / 1e9 / dt, 0.0)
            nf = max((nb - na) / 1e9 / dt, 0.0)
            both += min(gf, nf) * dt
        if measured <= 0:
            return None
        return round(both / measured, 4)


def _island_counters(island) -> dict:
    if island is None:
        return {"rounds": 0, "marshal_ns": 0, "exec_ns": 0, "back_ns": 0,
                "input_bytes": 0, "output_bytes": 0}
    return {
        "rounds": island.rounds,
        "marshal_ns": island.marshal_ns,
        "exec_ns": island.exec_ns,
        "back_ns": island.back_ns,
        "input_bytes": island.input_bytes,
        "output_bytes": island.output_bytes,
    }


def _build_inputs(args, mx, np):
    from coreml.vulkan_mel import extract_chunk_features
    import soundfile as sf

    pcm, rate = sf.read(Path(args.capture) / "audio" / "fixture.flac",
                        dtype="float32")
    if pcm.ndim > 1:
        pcm = pcm.mean(axis=1)
    if rate != 16000:
        raise SystemExit(f"fixture sample rate {rate}, want 16000")
    target = 480_000
    if pcm.size < target:
        pcm = np.concatenate([pcm, np.zeros(target - pcm.size, np.float32)])
    else:
        pcm = pcm[:target]
    waveform = mx.array(np.ascontiguousarray(pcm))
    with mx.stream(mx.gpu):
        mel = extract_chunk_features(waveform, duration_aware=False)
    mx.eval(mel.mel, mel.mask, mel.encoder_features, mel.encoder_mask)
    return {
        "input_features": mel.encoder_features,
        "attention_mask": mel.encoder_mask,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True,
                        help="encoder-source checkout (model.mil + model-root)")
    parser.add_argument("--capture", type=Path, required=True,
                        help="parakeet reference capture dir (audio/fixture.flac)")
    parser.add_argument("--bundles", type=Path, required=True)
    parser.add_argument("--worker", type=Path, required=True)
    parser.add_argument("--libane", type=Path, required=True)
    parser.add_argument("--pin", type=Path, default=None,
                        help="parakeet-runtime-pin.json; its assets seal the "
                             "resident session (recommended)")
    parser.add_argument("--scratch", type=Path, default=None)
    parser.add_argument("--arms", default="AC,GPU,AC,GPU",
                        help="comma-separated arms run in order; each arm is "
                             "a fresh runner+session. GPU = all-Vulkan control, "
                             "any other token is an MLX_OMARCHY_PLACED set.")
    parser.add_argument("--passes", type=int, default=4)
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()

    import mlx.core as mx
    mx.set_default_device(mx.gpu)

    from coreml.vulkan_encoder import AneIsland, EncoderRunner

    inputs = _build_inputs(args, mx, np)

    pin_assets = None
    if args.pin is not None:
        pin_assets = json.loads(args.pin.read_text()).get("assets")

    scratch = args.scratch or Path(
        tempfile.mkdtemp(prefix="ane-overlap-"))
    agx_path, ane_path = _engine_stat_paths()

    arms = [arm.strip().upper() for arm in args.arms.split(",") if arm.strip()]
    results = []
    with EngineSampler(agx_path, ane_path) as sampler:
        for arm in arms:
            island = None
            placed = frozenset()
            if arm != "GPU":
                island = AneIsland(
                    args.worker, args.libane, args.bundles, scratch,
                    deadline_ms=20000, seal_assets=pin_assets,
                )
                placed = frozenset(arm)
            runner = EncoderRunner(
                args.source / "model.mil", args.source / "model-root",
                island, placed=placed,
            )
            keep = None
            for i in range(args.warmup + args.passes):
                c0 = _island_counters(island)
                t0 = time.monotonic_ns()
                keep = runner.run(
                    inputs=inputs,
                    wanted={"encoder_hidden", "encoder_mask"},
                    stop_after="encoder_mask",
                )
                hidden = np.asarray(
                    keep["encoder_hidden"]).astype(np.float32)
                t1 = time.monotonic_ns()
                c1 = _island_counters(island)
                rec = {
                    "arm": arm,
                    "pass": i + 1,
                    "warmup": i < args.warmup,
                    "wall_ms": round((t1 - t0) / 1e6, 2),
                    "hidden_sha256": hashlib.sha256(
                        hidden.tobytes()).hexdigest()[:16],
                    "island": {k: c1[k] - c0[k] for k in c1},
                    "engines": sampler.engine_busy(t0, t1),
                    "overlap_frac": sampler.overlap_frac(t0, t1),
                }
                results.append(rec)
                if i >= args.warmup:
                    print(f"[meas] {arm} pass {i + 1}: "
                          f"wall={rec['wall_ms']:.1f} ms "
                          f"exec={rec['island']['exec_ns'] / 1e6:.1f} "
                          f"marshal={rec['island']['marshal_ns'] / 1e6:.1f} "
                          f"eng={rec['engines']} "
                          f"overlap={rec['overlap_frac']}", flush=True)
            if island is not None:
                island.close()
            del runner

    summary = {
        "arms": args.arms,
        "env": {
            k: v for k, v in os.environ.items()
            if k.startswith(("MLX_OMARCHY_", "ANE_"))
        },
        "passes": results,
    }
    text = json.dumps(summary, indent=1)
    if args.out:
        args.out.write_text(text)
    print(text[-3000:])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
