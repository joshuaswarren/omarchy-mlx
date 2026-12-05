# Greedy high-bits repack — dedicated one-dispatch primitive

Route B for the repack footprint measured in `2026-12-05-w7x-greedy-pack-step-4mi.md`
(~289 ms of first prefill at the corrected 4Mi chunk bound):
`fast::greedy_high_bits` + `shaders/greedy_high_bits.comp` replaces the
chunked Python bit-op chain in `_greedy_head` — one invocation per
64-code group, ~120 dispatches + 16 drains collapsed to one dispatch.
The mlx-lm patch prefers the op behind `hasattr(mx.fast, ...)`; the chunk
loop remains the fallback for builds without it.

## Environment

- Host: <m2-max-host> (Apple M2 Max, G14C), kernel `7.3.0-6-1-egpu-ARCH`
- Driver: Borealis (Honeykrisp-derived), Mesa `26.3.0-devel` git-`a47a8a6766`
  (`mesa-aurora 1:26.3.0_devel.20261201.234660.a47a8a6766b-1`), ICD
  `asahi_icd.aarch64.json`
- Wheel: `mlx_omarchy 0.32.4.dev202612051235+05026f8` (require-stamp
  `05026f8` asserted both arms — identical wheel, the only difference is
  generate.py)
- Binary provenance (`scripts/mlx_provenance.py`, captured this session):
  `verified: "match"` — `mlx/lib/libmlx.so` sha256
  `2335b3c09953a5b39c7a940d1bbd69066f6c177d5e842e1b748e0f574e25926d`
  == wheel RECORD hash; `mlx/core.cpython-314` so
  `032e83b23cd329450c56584622916f6de744f9c46236eccd4bf9cf4e4c088c87`
  == RECORD.
- Differentiator: two venvs, same wheel; generate.py sha256
  `8dedf28087a6` (op arm, `hasattr` -> `mx.fast.greedy_high_bits`) vs
  `6c5f2778d62f` (loop arm, merged-main 4Mi chunk loop). Both files
  applied via `patch -p1` onto pristine `mlx_lm-0.31.3` generate.py.
- Model: `SiddhJagani/Qwen3.8-2B-mlx-4Bit` snapshot
  `0867d98bfb174b042d88461c0e7c97b86b34b381` — embed_tokens.weight
  `[248320, 256] U32` (7,946,240 64-code groups; ~254 MiB in, ~191 MiB
  out in one dispatch).

## Results — op vs chunk loop, 3 interleaved rounds

In-process probe: model loaded once, 3 reps of 512-token prefill +
32-token decode, no sampler. rep0 carries the one-time repack;
rep1/rep2 reuse the cached plane, so rep0−rep1 isolates the repack
footprint. Cells alternate op,loop each round; every cell holds the
host GPU lock for its run. decode_ms ~231-243 everywhere (uniform
shared load); ids `3eb8025d80c0` identical in all 18 cells.

| round | arm | rep0 ms | rep1 ms | rep2 ms | footprint |
|---|---|---|---|---|---|
| r1 | op | 512.7 | 360.7 | 354.5 | ~155* |
| r1 | loop | 657.2 | 376.8 | 354.3 | ~291 |
| r2 | op | 396.9 | 362.7 | 368.8 | ~31 |
| r2 | loop | 664.5 | 395.2 | 358.4 | ~288 |
| r3 | op | 395.8 | 368.5 | 358.7 | ~32 |
| r3 | loop | 671.2 | 384.7 | 369.8 | ~294 |

*r1 op rep0 is inflated by the first-process shader-module compile; r2/r3
show the steady-state ~31 ms residual.

Medians: op rep0 396.9 vs loop rep0 664.5 — **first prefill -40%**;
repack footprint ~291 ms -> ~31 ms (**-89%**), consistent with the
~289 ms figure the 4Mi receipt isolated. Decode unchanged (repack is a
first-prefill-only cost). Output ids identical in every cell — the
primitive's bit plane is exact vs the chunked chain.

## Command

Each cell ran one in-process probe under
`VK_ICD_FILENAMES=<system icd>`: the model above loaded once, then three
prefill+decode reps (512-token prompt, prefill_step_size 512, 32 decode
tokens, no sampler), reporting prefill_ms, decode_ms and the generated
ids hash per rep. Three rounds; each round ran op then loop, each cell
taking the host GPU lock for its run.

## Patch apply check

`prepare-mlx.sh` applies the full series clean on this branch, including
`patches/mlx-fast-greedy-high-bits.patch` (ordered last; its context
spans earlier fast.* edits) and both `patches/mlx-lm-*greedy-prune.patch`
series (dry-run clean on pristine `mlx_lm-0.31.3` and `mlx_lm-0.32.2`
generate.py). `shaders/greedy_high_bits.comp` compiles under
glslangValidator 16.6.0 (SPIR-V emitted); the full `mlx` target builds
clean in an x86_64 `MLX_BUILD_OMARCHY=ON` configure.
