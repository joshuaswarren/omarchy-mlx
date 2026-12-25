# Inkling-2-Mini oQ4e-mtp: M5 Max (G17C) greedy verify + ABBA decode

M5 Max receipt for the DSpark MTP head against the **oQ4e runtime-layout
checkpoint** (`mlx-community/Inkling-2-Mini-oQ4e-mtp`). The sglang-native
oQ layout loads through `checkpoint.py` `_sanitize_runtime`; the drafter
(`mtp.safetensors`, `Inkling2ForConditionalGenerationMTP`: 3-layer
drafter, residual taps at loop visits 5/23/41/48, `markov_rank` 256
`rnn_hidden` head, `block_size` 8 — verbatim from the checkpoint's
`mtp_config`) attaches via `mlx_lm.models.inkling2.mtp.load_mtp` and
decodes through `mtp_generate_step`. This complements the 2026-12-12
receipt, which ran the same MTP weights against the `4bit` checkpoint.

## Environment

- **Host:** `m5max` (redacted), Omarchy Linux `aarch64`
- **Chip / GPU:** Apple M5 Max (`G17C B1`), reported by `bench_decode`
- **Kernel:** `7.3.0-k114c-ARCH-m5-3in1r2`
- **Mesa:** `mesa-aurora 1:27.0.0_devel.20261220.243657.d3ab9bb2a08-3`
  (`vulkan-aurora` same)
- **Vulkan ICD:** `/usr/share/vulkan/icd.d/aurora_icd.aarch64.json` —
  binds directly on this host at this Mesa vintage; the packaged
  Honeykrisp fallback line from the Dec-12 run does not appear.
- **Wheel provenance (`scripts/mlx_provenance.py`):**
  `mlx-omarchy 0.33.0.dev202612210520+1e405cff4`, `verified=match`
  (`core.cpython-312-aarch64-linux-gnu.so=sha256:0395335116d423bf`,
  `libmlx.so=sha256:ddcd03c187935718`), `harness=2a2fe1b45`
- **mlx_lm:** packaged `0.31.3` pristine wheel, `patches/` series applied
  at omarchy-mlx `2a2fe1b45` into a `PYTHONPATH` overlay
  (`series=patches`, `mlx_lm=0.31.3`)
- **Target model:** `mlx-community/Inkling-2-Mini-oQ4e-mtp` (snapshot
  `3eea042751cd296b7266628a8342c1749242e1fe`)
- **MTP draft weights:** `mtp.safetensors`
  `sha256=7c3b651317f01f73bcf4e1dceba66ef8b7e1a1eac6bc171e882e690a4b10a1d2`
  (byte-identical to the file in the `4bit` repo)
- **Placement:** `uclamp_min=1024` via `perf_placement.apply_from_env`
- **GPU exclusion:** `/tmp/m5-gpu.lock` held with `flock` for the whole
  run

## Procedure

`scripts/inkling2_mtp_abba.py --model <oQ4e-mtp snapshot> --prompt
"Write a haiku about the sea." --tokens 128 --cycles 2` — 8 legs
alternating greedy / mtp / mtp / greedy per cycle, each leg a
`bench_decode.py` subprocess, decode pinned at 128 tokens (`--temp 0`).
Full command output: `abba-m5-oq4e.log`; machine row:
`abba-m5-oq4e.jsonl`; one full `--mtp` leg with provenance line:
`leg-mtp-full.log`.

## Result

- **Verify GREEN:** identical `ids_sha256_16 = e6a752177f4651cd` on all
  8 legs (first `[200001, 200008, 371]`, last `[8, 196977, 18]`). The
  draft+verify path emits the greedy token ids exactly on the oQ4e
  checkpoint; a standalone `--mtp` leg reproduces the same digest.
- **Speed:** greedy median **81.61 tok/s**, mtp median **68.92 tok/s**
  -> **0.8446x**. Draft-accept was exactly 8 of 128 emitted tokens on
  every mtp leg. Better than the 4bit checkpoint's 0.7698x (Dec 12) but
  still below parity — the verify pass costs more than the draft
  accepts back at this head and wheel. Reported as measured.
