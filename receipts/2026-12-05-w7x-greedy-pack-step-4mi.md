# Greedy high-bits repack — correct the bound to 4M packed words

Amend to `2026-12-05-w7x-greedy-pack-step.md` (merged `65bed9493e`): that
receipt's step formula `max(4096, 8Mi // cols)` overshoots. Post-merge
uncontended measurement shows the 32768-step arm **regresses** first prefill
~18% vs stock; a step sweep puts the optimum at **16384 rows = 4Mi bound**.
This change ships `max(4096, 4 * 1024 * 1024 // emb.weight.shape[1])`
(step = 16384 at cols=256, 13107 at cols=320). Output bits unchanged.

## Why the first receipt measured wrong

The original A/B ran interleaved under a foreign thermal soak. Under that
contention each per-chunk `mx.eval` drain stalls behind foreign GPU work, so
fewer drains (bigger chunks) win — 32768 beat 16384. Uncontended the picture
inverts: per-chunk drains pipeline host-emit against GPU-exec, and the larger
transient nibble planes (step*cols*8 u32 = 256 MiB at 32768) starve the rest
of first prefill. The 8Mi bound optimized for the artificial regime.

## Environment

- Host: <m2-max-host> (Apple M2 Max, G14C), kernel `7.3.0-6-1-egpu-ARCH`
- Driver: Borealis (Honeykrisp-derived), Mesa `26.3.0-devel` git-`a47a8a6766`
  (`mesa-aurora 1:26.3.0_devel.20261201.234660.a47a8a6766b-1`), ICD
  `asahi_icd.aarch64.json`
- Wheel: `mlx_omarchy 0.32.4.dev202611300127+399b30372196ba8dc0345eebe881ef91a22656b2` (require-stamp `399b3037` asserted every run)
- Binary provenance (same venv, `scripts/mlx_provenance.py`, captured this
  session): `verified: "match"`, `version_match: true` —
  `mlx/lib/libmlx.so` sha256 `963629f2bde53bb1a91fe6b1480e8d62d2141cb5c34c8b9246291fc24d6ddea3`
  == wheel RECORD hash; `mlx/core.cpython-314` so
  `1b611ac52216026f7130b2bd4faa2db027748ffff85383c01098da1fbd33e1e7` == RECORD.
- Differentiator: single venv, `MLX_GREEDY_REPACK_STEP` / `MLX_GREEDY_REPACK_EVAL`
  env knobs in generate.py (sha256 `b4af03bb58a4`) — identical code path,
  identical verified wheel
- Model: `SiddhJagani/Qwen3.8-2B-mlx-4Bit` snapshot `0867d98bfb174b042d88461c0e7c97b86b34b381` — embed_tokens.weight `[248320, 256] U32`
- Harness: an in-process probe — 3 prefills; rep0 includes the one-time
  repack, rep1/rep2 exclude it. rep0−rep1 isolates the repack footprint.
- All cells below share decode_ms ~106-109 (uniform light foreign load);
  ids `3eb8025d80c0` identical in every cell.

## Results — step × eval matrix, Qwen3.8-2B-4bit, 3 interleaved rounds

| step | eval | rep0 med ms | rep1 med ms | footprint |
|---|---|---|---|---|
| 4096 (stock) | 1 | 883.6 | 546.7 | ~337 |
| 16384 (this change) | 1 | **842.1** | 553.4 | **~289** |
| 32768 (merged) | 1 | 1039.9 | 541.2 | ~499 |
| 4096 | 0 | 949.1 | 554.7 | ~394 |
| 16384 | 0 | 1050.6 | 542.2 | ~508 |
| 32768 | 0 | 1219.8 | 543.0 | ~677 |

- 16384 + per-chunk eval is the global optimum: −4.7% vs stock, −19.0% vs the
  merged 32768.
- eval=0 (batched drains) loses at every step — the lazy-graph confound that
  could have explained the earlier C32K win is ruled out.
- Deeper step sweep under the same load adds: 65536 → rep0 ~1237ms
  (monotonic degradation past 32768).

## Generality — Qwen3.5-4B-4bit (cols=320), step sweep 4096..32768

All cells rep0 ∈ [743, 785]ms, rep0 ≈ rep1: the repack contributes ~nothing on
this model (greedy head barely engages) and the bound is **neutral** there.
ids `90b1d4b6d286` identical everywhere.

## What remains

The repack still costs ~300ms of first prefill (rep0−rep1) even at the optimum
chunking — the Python bit-op chain's floor. A dedicated repack kernel
(one dispatch, Route B in `patches/mlx-fast-greedy-argmax.patch` scope) is the
only remaining upside; deferred as a separate change.

## Command

Each cell ran one in-process probe: the model above loaded once, then three
prefill+decode reps (512-token prompt, prefill_step_size 512, 128 decode
tokens, no sampler — the greedy head engages), reporting prefill_ms,
decode_ms and the generated ids hash per rep. The probe read
`MLX_GREEDY_REPACK_STEP` (chunk rows) and `MLX_GREEDY_REPACK_EVAL`
(per-chunk drain on/off) from the environment of the same installed
generate.py, under
`VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/asahi_icd.aarch64.json`.

Interleaving: three rounds; each round ran the six cells in the fixed order
4096/16384/32768 with eval=1 then 16384/32768/4096 with eval=0, each cell
taking the measurement host's GPU lock for its run. Decode_ms ~106-109 in
every cell shows foreign load stayed uniform across the matrix.

## Patch apply check

`patch --dry-run` clean on pristine `mlx_lm-0.31.3` generate.py (series
`patches/mlx-lm-greedy-prune.patch`) and `mlx_lm-0.32.2` (series
`patches/mlx-lm-0.32/`); stepped code line verified `4 * 1024 * 1024` in both.
