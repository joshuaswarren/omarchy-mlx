# Arc Pro B60 (BMG G21) prefill: cap 1024 plus 16-row tail alignment, +55% at N=512 and +64% at N=2048, ids identical

Prefill of Qwen3.8-9B-4Bit on the Intel Arc Pro B60 is **+55.71% at N=512
(306.23 -> 476.83 tok/s) and +75.03% at N=2048 (321.22 -> 562.23 tok/s)** in a strict
interleaved ABBA (1 warmup + B A A B x3 = 13 legs per N, one release wheel built from the PR commit, one venv),
`ids_sha256_16` identical on every leg, device `Intel(R) Arc(tm) Pro B60 Graphics (BMG G21)`
on every leg. Gate: default-ON at >= +3.0%; this is default-ON for the B60 only.

Two things were wrong, both in the mlx-lm patch series, not in a kernel:

1. **The B60 sat on the unlisted-part fence cap of 64 tokens** (a 2048-token prompt = 32
   chunk evals). The RX 9070 cap move (#2528) found the same row missing for its part.
2. **The final prefill chunk is ragged, and a ragged chunk runs the slow tile.**
   `generate_step` leaves the last prompt token for the first decode step, so a prompt
   of N tokens prefills N - 1 rows. The Intel qmm prefill route
   (`QmmPrefillIntelBF16M32`, 32-row tile) takes only multiples of 16 rows; any other
   row count falls to `QmmPrefillCoopmat16XeBF16`, which is **2.1x slower per row**. With
   cap 512 a 512-token prompt is one 511-row chunk, so the whole prefill ran the slow
   tile and a bigger cap made N=512 slower, not faster (ladder below).

Change (`patches/mlx-lm-fence-step-cap.patch`, both series): a `("Pro B60", 1024)` cap row,
and `_omarchy_prefill_chunk`, which rounds the final chunk down to a multiple of 16 on
listed parts (the B60 only) so the remainder (under 16 rows) becomes one small extra
chunk. Kill switches: `MLX_OMARCHY_PREFILL_ALIGN=0`, `MLX_OMARCHY_FENCE_CAP=0`.

## Profile first (diagnostics wheel, not valid for timing)

`profile_prefill.py`, `MLX_OMARCHY_GPU_PROFILE`, one warm prefill plus one measured prefill
per file, so counts are doubled and means are exact.

Unaligned, N=512, chunk 256 (chunks are 256 and 255 rows): the same call shape runs
two different kernels depending only on whether the row count is a multiple of 16.

| N=12288 projection (grid x = 384) | rows | kernel | mean per dispatch |
|---|---|---|---|
| chunk 1 | 256 | `QmmPrefillIntelBF16M32` | 2,483 us |
| chunk 2 | 255 | `QmmPrefillCoopmat16XeBF16` | 5,248 us |

Unaligned, N=512, one chunk (511 rows): every qmm prefill dispatch is
`QmmPrefillCoopmat16XeBF16` (10,284 us at grid x = 384), 72% of GPU busy time.

Aligned, N=2048, chunk 512: `QmmPrefillIntelBF16M32` is 67.7% of GPU busy time (5.56 s of
8.22 s), `GatedDeltaPrefillBF16` 12.1%; the gate projection at 512 rows takes 4,924 us
(about 10.5 TFLOP/s for 2x512x12288x4096 FLOP).

Fence safety (aligned, diagnostics wheel): longest single dispatch 6.1 ms at chunk 512,
11.5 ms at 1024, 22.5 ms at 2048; longest single submission GPU span 157 ms, which is the
small tail chunk (1,193 dispatches in one submission, 243 qmm calls each reading all the
weights); prefill-chunk submissions are 57 ms at chunk 1024. All far under the
1000 ms drm_sched timeout; no fence or fault lines were seen in any run.

## Ladder (explicit chunk size, 2 reps; `ladder.sh`, median tok/s)

The profiles and ladders ran on builds of a development branch that carried an unrelated
decode-side fold (default-on for BMG, no prefill kernel change); the gate run below was
re-run on a release wheel built from the PR commit and supersedes any absolute number here
(its cap-64 arm at N=2048 is 321 tok/s against 343 in the ladder).

Unaligned (`MLX_OMARCHY_PREFILL_ALIGN=0`); cap 64 is the current default for the B60:

| N | 64 | 128 | 256 | 512 | 1024 | 2048 |
|---|---|---|---|---|---|---|
| 512 | 309.5 | 368.5 | 368.6 | 311.3 | 311.4 | 311.4 |
| 2048 | 342.9 | 432.3 | 464.8 | 464.6 | 417.5 | 328.4 |

Cap alone peaks at +19% (N=512, chunk 128 to 256) and +36% (N=2048, chunk 256 to 512);
N=512 gets nothing at 512 or above because the single 511-row chunk is ragged.

Aligned:

| N | 64 | 128 | 256 | 512 | 1024 | 2048 |
|---|---|---|---|---|---|---|
| 512 | 304.1 | 381.0 | 435.0 | 479.6 | 479.3 | - |
| 2048 | 338.8 | 431.9 | 481.8 | 534.3 | 562.8 | 573.5 |
| 4096 | - | - | - | 536.1 | 565.1 | 574.0 |

Chunk 1024 is the pick: within 2% of chunk 2048 at N=2048 and N=4096, half the
per-dispatch time, smaller scratch. `ids_sha256_16` is identical at every rung and with
or without alignment (`4938cba0a457972c` at 512, `c3f56a0529a0f6fa` at 2048,
`9060bbcbe4c398fd` at 4096).

## Gate run: strict interleaved ABBA (`abba.sh`)

B = main's behaviour on this part (explicit chunk 64, which is exactly what the unlisted-part
cap of 64 yields, with alignment off); A = the patch's default path (cap table row 1024 plus
alignment). Same release wheel built from the PR commit (the installed `libmlx.so` checked by hash
against the wheel's), same venv with the full patch series applied, one process per leg
(1 in-process warm prefill, then the measured prefill; 16 greedy tokens hashed).
One warmup leg, then B A A B x3.

| N | B median tok/s | A median tok/s | delta | pair deltas | ids (all 12 legs) |
|---|---|---|---|---|---|
| 512 | 306.23 | 476.83 | **+55.71%** | +56.5 / +54.6 / +55.9% | `4938cba0a457972c`, identical |
| 2048 | 321.22 | 562.23 | **+75.03%** | +75.1 / +75.3 / +74.9% | `c3f56a0529a0f6fa`, identical |

Per-leg values are in `pf-abba.log`. Spread inside an arm: B 1.5% / A 0.5% at N=512, B 0.4% / A 0.1% at N=2048.
An earlier run of the same ABBA on a development-branch wheel (not the PR commit) gave +55.19% at N=512 and
+64.04% at N=2048; the venv's pip shim had installed the wheel into a different venv, which is why the
run above repeats it with the installed library verified.

## Caveats

- Greedy ids on one repeated-sentence prompt, 16 tokens, are a weak probe of chunk-size
  numerics (the G17C ladder saw ids change with chunk size). Aligning moves up to 15 rows
  at the tail from the 16x16 coopmat tile to the 32-row Intel tile, and rows of the two
  tiles are not shown to be bit-equal; the measured ids do not move on three prompt
  lengths at every rung.
- Other Intel Arc parts (for example the B580, same BMG G21 die) are not measured and keep
  cap 64 and upstream chunking; the row and the alignment are tagged `Pro B60`.
- The tail alignment applies to `generate_step` (single request) and to the Inkling2 MTP and
  LoopAhead prefill loops (`mlx-lm-inkling2-mtp.patch`, `mlx-lm-inkling2-loopahead.patch`,
  both routed through `_omarchy_prefill_chunk`; the ABBA above measured `generate_step` only).
  The batch generator and the speculative-decoding prefill keep upstream chunking.
- Decode is not touched; the decode ids in each leg are part of the hash above.
- Next lever: `QmmPrefillIntelBF16M32` is 68% of prefill GPU time at about 10 TFLOP/s;
  `GatedDeltaPrefillBF16` is 12%. A faster tile is the next prefill step, and out of scope
  here.

## Gates

- `python3 -m pytest tests/test_mlxlm_prefill_step.py`: 85 passed, 1 skipped (both patch
  series apply with `--fuzz=0`; new tests pin the cap row, the B60-only alignment, the
  kill switch, the MTP and LoopAhead prefill loops (their patched loop bodies are executed
  with a stub model and must produce the `generate_step` schedule), and the chunk schedule: 512 tokens at chunk 512 -> `[496, 15]`, at 256 ->
  `[256, 240, 15]`; other devices keep `[511]`).
- `bash scripts/apply-mlx-lm-patches.sh` applies the whole series cleanly to a pristine
  mlx-lm 0.32.0 tree. `tests/test_apply_mlxlm_series.py` has the same 8 environment
  failures with and without the change (no Honeykrisp ICD on the test host).
- `python3 proofs/verify_pin.py` -> 13 source pins match;
  `python3 scripts/ci/fused_parity_gate.py check` -> exit 0.

Reproduce: build the release wheel, apply the series to the venv's mlx-lm, then
`receipts/2026-12-17-b60-prefill-tail-align/abba.sh` (needs `VENV`, `MODEL`, `BENCH` =
`prefill_bench.py`, `GUARD_DIR` = the directory holding `defer_tokens_guard.py`), with the
Intel ICD pinned by exact path (`VK_ICD_FILENAMES` and `MLX_OMARCHY_FOREIGN_ICD` =
`/usr/share/vulkan/icd.d/intel_icd.json`), the GPU lock held per leg and the device name
checked in each leg's JSON. Without the pin, mlx runs on the integrated GPU.

Author-Model: anthropic/claude-sonnet-5-5
