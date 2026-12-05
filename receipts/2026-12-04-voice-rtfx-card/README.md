# Voice RTFx card row (R102) — 2026-12-04

One-command voice RTFx runner matching the card-row contract: synthesize a
fixed phrase with the local Kokoro voice card (mlx-omarchy assistant
synthesis, kokoro-82m-bf16 assets), measure RTFx = audio seconds / wall
seconds, emit the card-row line plus a machine-readable receipt and a wav.

## Command

```
python3 scripts/voice_rtfx_card.py [--voice af_heart] [--phrase "..."] \
    [--reps 3] [--outdir DIR]
```

The card-row line the contract quotes:

```
voice=af_heart phrase_s=9 audio_s=3.475 synth_ms=11504.7 RTFx=0.30 wav=/tmp/voice-rtfx-card/voice-card.wav
```

## Receipt (jwm1, aarch64, CPU tier — no GPU assist for Kokoro)

- voice `af_heart`, phrase "The quick brown fox jumps over the lazy dog."
  (9 words), 2 reps after install.
- audio 3.475 s @ 24 kHz; synth 11504.7 ms best of 2 (11692.5 second rep);
  **RTFx 0.30**.
- wav + json written to `--outdir` (`voice-card.wav`, `voice-card.json`).
- Assets: `~/.local/share/mlx-omarchy/voice/kokoro-82m-bf16`
  (kokoro-v1_0.safetensors, voices/, config.json).

## Runtime dependencies the runner needs (installed on jwm1 this session)

`mlx_audio==0.5.6`, `misaki`, `num2words`, `spacy` +
`en_core_web_sm` (the explosion wheel), `espeakng-loader>=0.2.0`,
`phonemizer>=3.2.1`. The synthesis import chain needs all of them; the
assistant package guards each import with a targeted error naming the
missing wheel.

## Interpretation note

RTFx 0.30 is the jwm1 CPU-tier number (Kokoro on CPU with no GPU assist);
this row's contract is the runner + receipt, not a speed claim. GPU-tier
hosts rerun the same command and quote their own row.
