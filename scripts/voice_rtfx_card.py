#!/usr/bin/env python3
"""R102 voice RTFx card-row runner: one command, card-row contract output.

Usage: voice_rtfx_card.py [--voice af_heart] [--phrase "..."] [--reps 3]
       [--outdir DIR]

Synthesizes PHRASE with the local Kokoro voice card (mlx-omarchy assistant
synthesis, kokoro-82m-bf16 assets), measures RTFx = audio seconds / wall
seconds per rep, writes <outdir>/voice-card.wav + voice-card.json, and prints
the card-row line:
  voice=<v> phrase_s=<n> audio_s=<a> synth_ms=<m> RTFx=<r> wav=<path>
"""
import argparse
import json
import os
import sys
import time
import wave

import numpy as np

ASSETS = os.path.expanduser(
    "~/.local/share/mlx-omarchy/voice/kokoro-82m-bf16")
SERVE = "/home/joshuawarren/src/omarchy-mlx/serve"
sys.path.insert(0, SERVE)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--voice", default="af_heart")
    ap.add_argument("--phrase",
                    default="The quick brown fox jumps over the lazy dog.")
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--outdir", default="/tmp/voice-rtfx-card")
    a = ap.parse_args()
    os.makedirs(a.outdir, exist_ok=True)

    import mlx.core as mx  # noqa: F401  (the synthesis import needs it)
    from mlx_omarchy_assistant import synthesis

    streamer = synthesis._kokoro_streamer(ASSETS)

    audio = None
    ms = []
    for i in range(a.reps):
        t0 = time.perf_counter()
        chunks = [np.asarray(c, dtype=np.float32).reshape(-1)
                  for c in streamer(a.phrase, a.voice)]
        audio = np.concatenate(chunks) if chunks else np.zeros(1, np.float32)
        dt = (time.perf_counter() - t0) * 1000.0
        ms.append(dt)
        print(f"rep {i}: {dt:.1f} ms, {len(audio)} samples", flush=True)

    sr = 24000
    audio_s = len(audio) / sr
    synth = min(ms)  # the card row quotes the best warm pass
    rtfx = audio_s / (synth / 1000.0)
    wav_path = os.path.join(a.outdir, "voice-card.wav")
    with wave.open(wav_path, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes((np.clip(audio, -1, 1) * 32767).astype(np.int16).tobytes())

    receipt = {
        "row": "R102",
        "voice": a.voice,
        "phrase": a.phrase,
        "reps": a.reps,
        "synth_ms_best": round(synth, 1),
        "synth_ms_all": [round(m, 1) for m in ms],
        "audio_s": round(audio_s, 3),
        "RTFx": round(rtfx, 2),
        "sample_rate": sr,
        "wav": wav_path,
        "assets": ASSETS,
    }
    json_path = os.path.join(a.outdir, "voice-card.json")
    with open(json_path, "w") as f:
        json.dump(receipt, f, indent=2)
    print("voice=%s phrase_s=%d audio_s=%.3f synth_ms=%.1f RTFx=%.2f wav=%s"
          % (a.voice, len(a.phrase.split()), audio_s, synth, rtfx, wav_path))
    print("receipt:", json_path)


if __name__ == "__main__":
    main()
