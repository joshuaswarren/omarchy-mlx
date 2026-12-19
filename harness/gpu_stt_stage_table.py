"""V2 RTFx-gap stage table over the real GPU STT worker. Resumable.

Drives ``gpu_stt._WorkerHandle`` directly — the same framed worker
``Recognition.transcribe`` uses on the GPU backend — with
``MLX_OMARCHY_GPU_STT_STAGES`` on, so every response carries ``stage_ms``
({load, resample, mel, encoder, decoder, post, request_total,
generate_calls}). ``recognition.transcribe`` drops that field; this script
keeps it.

    MLX_OMARCHY_GPU_STT_STAGES=on python3 harness/gpu_stt_stage_table.py \
        --run ~/scratch/v2-stages-run1

Reads the staged corpus at ``--agents`` (default ``~/agents/SpeechInputGpu``)
through ``corpus/manifest.json`` — the same manifest ``eval_run.py`` uses.
Writes one JSON line per clip to ``<run>/stage_clips.jsonl`` (skips utt_ids
already there), then ``<run>/stage_table.json`` and prints the ranked
markdown table: stages sorted by summed milliseconds with share of
``request_total``. ``load`` is worker-startup cost paid once; the rest are
per-request sums over the corpus.
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("MLX_OMARCHY_GPU_STT_STAGES", "on")

import numpy as np
import soundfile as sf

from mlx_omarchy_assistant import gpu_stt

STAGES = ("load", "resample", "mel", "encoder", "decoder", "post")


def load_manifest(agents: Path):
    manifest = json.loads((agents / "corpus" / "manifest.json").read_text())
    samples = []
    for s in manifest["samples"]:
        audio = Path(s["audio_path"])
        if not audio.is_absolute():
            audio = agents / "corpus" / audio
        samples.append((s["utt_id"], s.get("subset", ""), audio, float(s.get("duration_s", 0.0))))
    return samples


def f32_payload(path: Path):
    audio, rate = sf.read(path, dtype="float32")
    if audio.ndim > 1:
        audio = audio.mean(axis=1)
    payload = np.ascontiguousarray(np.clip(audio, -1.0, 1.0), dtype="<f4").tobytes()
    return payload, rate, len(audio) / rate


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--agents", type=Path,
                        default=Path.home() / "agents" / "SpeechInputGpu",
                        help="staged corpus root holding corpus/manifest.json")
    parser.add_argument("--data-home", type=Path, default=None,
                        help="omarchy-mlx data home holding voice/parakeet-tdt-0.6b-v3 "
                             "(default: <agents>/home)")
    parser.add_argument("--run", type=Path, required=True, help="output run directory")
    parser.add_argument("--limit", type=int, default=0, help="cap clips (0 = all)")
    args = parser.parse_args()

    data_home = args.data_home or (args.agents / "home")
    model_dir = gpu_stt.model_dir(data_home)
    if not gpu_stt.model_verified(data_home):
        print(f"parakeet model not verified under {model_dir}; run prepare/download first",
              file=sys.stderr)
        return 2

    run = args.run
    run.mkdir(parents=True, exist_ok=True)
    clips_out = run / "stage_clips.jsonl"
    done = {json.loads(line)["utt_id"] for line in clips_out.read_text().splitlines()} \
        if clips_out.exists() else set()

    samples = load_manifest(args.agents)
    if args.limit:
        samples = samples[:args.limit]

    worker = gpu_stt._WorkerHandle(model_dir)
    n = 0
    try:
        with clips_out.open("a") as out:
            for utt_id, subset, audio_path, _dur in samples:
                if utt_id in done:
                    continue
                try:
                    payload, rate, audio_s = f32_payload(audio_path)
                except Exception as exc:
                    row = {"utt_id": utt_id, "subset": subset, "error": f"read: {exc}"}
                    out.write(json.dumps(row) + "\n")
                    out.flush()
                    continue
                t0 = time.monotonic()
                try:
                    resp = worker.request(
                        {"op": "transcribe", "sample_rate": rate,
                         "deadline_ms": 90_000},
                        payload, timeout=130.0, cancel=None)
                    wall_s = time.monotonic() - t0
                    stages = resp.get("stage_ms") or {}
                    row = {"utt_id": utt_id, "subset": subset,
                           "audio_s": round(audio_s, 3),
                           "wall_s": round(wall_s, 3),
                           "transcript_chars": len(resp.get("transcript", "")),
                           "stage_ms": stages}
                except Exception as exc:
                    row = {"utt_id": utt_id, "subset": subset,
                           "audio_s": round(audio_s, 3),
                           "error": f"{type(exc).__name__}: {exc}"}
                out.write(json.dumps(row) + "\n")
                out.flush()
                os.fsync(out.fileno())
                n += 1
                if n % 25 == 0:
                    print(f"{n} clips", file=sys.stderr)
    finally:
        worker.shutdown()

    # Totals come from the whole clips file, not just this run's share, so a
    # resumed run still reports the full corpus. ``load`` is worker-startup
    # cost reported identically on every response — take it once, not summed.
    totals = {stage: 0.0 for stage in STAGES}
    totals.update(request_total=0.0, audio_s=0.0, wall_s=0.0, calls=0)
    seen_load = False
    corpus_clips = 0
    for line in clips_out.read_text().splitlines():
        row = json.loads(line)
        stages = row.get("stage_ms")
        if not stages:
            continue
        corpus_clips += 1
        for stage in STAGES:
            if stage == "load":
                if not seen_load:
                    totals["load"] = float(stages.get("load", 0.0))
                    seen_load = True
            else:
                totals[stage] += float(stages.get(stage, 0.0))
        totals["request_total"] += float(stages.get("request_total", 0.0))
        totals["calls"] += int(stages.get("generate_calls", 0))
        totals["audio_s"] += float(row.get("audio_s", 0.0))
        totals["wall_s"] += float(row.get("wall_s", 0.0))

    table = {
        "agents": str(args.agents), "data_home": str(data_home),
        "model_dir": str(model_dir),
        "stages_env": os.environ.get("MLX_OMARCHY_GPU_STT_STAGES"),
        "clips_this_run": n, "clips_total": corpus_clips,
        "totals": {k: round(v, 1) for k, v in totals.items()},
        "rtfx_request_total": round(totals["audio_s"] / (totals["request_total"] / 1000.0), 2)
        if totals["request_total"] else None,
        "rtfx_wall": round(totals["audio_s"] / totals["wall_s"], 2) if totals["wall_s"] else None,
    }
    (run / "stage_table.json").write_text(json.dumps(table, indent=1))

    ranked = sorted(((s, totals[s]) for s in STAGES if s != "load"),
                    key=lambda kv: -kv[1])
    print("| rank | stage | total ms | share of request_total |")
    print("|---|---|---|---|")
    req = totals["request_total"] or 1.0
    for i, (stage, ms) in enumerate(ranked, 1):
        print(f"| {i} | {stage} | {ms:.0f} | {100.0 * ms / req:.1f}% |")
    print(f"| - | load (once) | {totals['load']:.0f} | n/a |")
    print(f"| - | request_total | {totals['request_total']:.0f} | 100% |")
    print(f"audio_s={totals['audio_s']:.1f} wall_s={totals['wall_s']:.1f} "
          f"rtfx_wall={table['rtfx_wall']} rtfx_request={table['rtfx_request_total']} "
          f"clips={corpus_clips}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
