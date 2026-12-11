# w80: G17S (Apple M5 Pro) QMM prefill -> 32-row coopmat tile (rows128/64/SG4 exclusion)

## Claim

On G17S the capability-admitted 128-row SG8 K64 coopmat prefill tile
(`qmm_coopmat_rows128_requested` falls through to the DEC-17 capability
default) loses to the 32-row `QmmPrefillCoopmatBF16Xbf16FullN` pick.
Measured on the real part on a current-main wheel: +5.2% pf512 and
+1.4% pf2048 on Qwen3-4B-4bit, +5.8% pf512 on Qwen3.8-2B-4bit, greedy
ids identical in every arm and pair.

Admission: `qmm_coopmat_rows128_requested`,
`qmm_coopmat_rows64_requested` and `qmm_coopmat_sg4_requested` all
exclude G17S, so the fallback-route shapes take the 32-row tile the
`MLX_OMARCHY_QMM_COOPMAT_ROWS=32` env arm already measured. Explicit
`QMM_COOPMAT_ROWS` env values still override, so the escape hatch is
unchanged.

## Environment

- Board: Apple M5 Pro (G17S B1), MacLab V2 host (15-CPU / 16-GPU bin;
  `nproc` = 15, devicetree `compatible = apple,agx-g17s`, SoC t6050)
- Kernel: 7.3.0-17.v272-28-ARCH
- Mesa: Borealis 78d870ebcc (mesa-aurora 1:26.3.0_devel.20261208.236031.78d870ebcc3-1)
- Wheel: `mlx_omarchy-0.32.4.dev202612112120+5caa93e7ca` (built from
  worktree at commit 5caa93e7c, provenance-pinned; the env arm forces
  the exact dispatch the shipped exclusion produces, so the
  measurement arm is the shipped code path)
- mlx-lm: vendored patched 0.31.3
- Models: mlx-community/Qwen3-4B-Instruct-2507-4bit
  (model.safetensors.index.json sha256 `388d811b8b7c2608`);
  SiddhJagani/Qwen3.8-2B-mlx-4Bit
- Harness: `scripts/bench_decode.py`, `--temp 0`,
  `MLX_OMARCHY_DEFER_TOKENS=0`, `HF_HUB_OFFLINE=1`

Exact arm command (B arm adds `MLX_OMARCHY_QMM_COOPMAT_ROWS=32`):

    python scripts/bench_decode.py \
      --model mlx-community/Qwen3-4B-Instruct-2507-4bit \
      --prompt "$(cat /tmp/p512.txt)" --tokens 64 --temp 0

## Mechanism (dispatch-trace verified)

`MLX_OMARCHY_TRACE_DISPATCH=1` kernel histograms on a pf512 prefill
(kernel ids at wheel commit `+5caa93e7ca`): the default arm dispatches
`QmmPrefillCoopmatSG8BF16X32FullNLdsPadK64ShiftM` (kernel 842, 128-row
SG8) on the big fallback shapes; `QMM_COOPMAT_ROWS=32` dispatches
`QmmPrefillCoopmatBF16Xbf16FullN` (kernel 1150, 32-row Xbf16) on the
same shapes. `ROWS=32` makes all three requested() gates return false,
which is exactly what the shipped G17S exclusions do.

## Numbers (prefill tok/s, interleaved ABBA)

pf512, Qwen3-4B-4bit (prompt_tokens 521), 4 pairs:

| leg | A default (SG8-128) | B ROWS=32 |
|-----|---------------------|-----------|
| 1   | 558.45              | 587.97    |
| 2   | 558.10              | 586.33    |
| 3   | 558.52              | 588.00    |
| 4   | 558.11              | 586.32    |

median 558.2 -> 587.0 tok/s = **+5.2%**, 4/4 pairs.
(ids_sha256_16 `529c0919b4e7965d` identical, every leg.)

pf2048, Qwen3-4B-4bit (prompt_tokens 2569), 3 pairs:
A 676.3 / 680.6 / 676.4 (median 679.8); B 689.3 / 689.6 / 689.5 ->
**+1.4%**, 3/3 pairs (ids_sha256_16 `4efd53a8d939723a` identical).

pf512, Qwen3.8-2B-mlx-4Bit, 2 pairs:
A 1339.9 / 1337.5 (median 1338.7); B 1416.6 / 1415.6 (median 1416.1) ->
**+5.8%**, 2/2 pairs (ids_sha256_16 `8bfee5fc13a14317` identical).

## Why exclusions and not an apple_gpu_cores row

The part's real count is 16 cores (this unit's bin); adding
`apple_gpu_cores` would arm the occupancy floors and activate the
rows128/rows64 gates for eligible shapes -- the opposite of the
measured direction. The exclusion is the minimal change that
reproduces the measured env=32 dispatch: rows128 false, rows64 false,
sg4 false, all other gates untouched.

## Stale-wheel artifact, recorded for honesty

An earlier round of this audit measured +16% pf512 for the M16 tile
swap -- on release wheel v0.7.56 `+9a89fad90`, where G17S took the
32-row `LdsPad` tile. On current main, G17S already takes the 128-row
SG8 tile via the capability fallback (baseline 558 vs 434 tok/s), so
that finding does not survive a rebase. The numbers above are all on
the `+5caa93e7ca` wheel.

## Parity

64-token greedy ids identical in every arm and pair at both prompt
lengths and both models (prefill-tile swaps keep one output's k chain
identical by construction). Decode path untouched (matrix_m <= 16
returns before the gates).

## Swept and rejected (same board, same session)

- `QMM_NAX_BF16=1`: +11.3% pf512 on the stale wheel but ids differ --
  not bit-exact, rejected.
- `SDPA_ONLINE=1`: ~+4.8% decode but ids diverge at 64 tokens.
- `SDPA_FLASH_NAX_BF16=1`: -8% prefill.
- `GDN_RECUR32` mode 1/2 (2B prefill): +1.3% pf512 / +1.7% pf2048,
  under the bar; pf2048 ids differ.
- All other decode gates on Qwen3-4B (wave_sched, argreduce, lse,
  qmv_batch, vocab_tail, greedy_word, rope_epi, outgate_fold,
  qmm_vec_token_fold, norm_*): flat, 93.7-94.1 vs 93.96 tok/s.

## Verification

- Standalone harness compiled against this worktree's
  `qmm_prefill_select.h` + `compute.h` (g++ -std=c++20): G17S caps
  returns false on all three gates; an unlisted device under the same
  simulated caps returns true on all three. 6/6.
- capsim TEST_CASE added in
  `overlay/tests/omarchy/test_capability_simulation.cpp`.
