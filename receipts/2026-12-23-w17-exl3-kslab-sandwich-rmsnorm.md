# w17: EXL3 GEMV K-slabs and fused sandwich RMSNorm (both opt-in, bit-exact, not timed on a GPU)

Source: workbook #332. Methods from turboderp-org/exllamav3 (MIT): #813 (K-slabs, Scorpoon) and #835 (sandwich
RMSNorm, lazm0). Both kernels here are written for this backend; no upstream code is copied.

## What landed

| Feature | Switch | Default |
|---|---|---|
| `Exl3GemvMr` as a chain of dispatches over contiguous input ranges | `MLX_OMARCHY_EXL3_KSLAB_MB=auto` (above 600 MiB, slabs of at most 512 MiB) or `=N` | off |
| `mx.fast.rms_norm_sandwich`: post-norm + residual add + next pre-norm in one dispatch | `MLX_OMARCHY_SANDWICH_NORM=1` | off, the call builds the separate ops |

Muse Glimmer calls `rms_norm_sandwich` at both boundaries of every layer, including the one into the final norm.

Both are off because neither has been timed on hardware. The RX 9070 was not available to this lane.

## Bit parity

Upstream #813 carries the reduced column partial between slabs. That regroups the sum, and its test compares slabs with
the single pass at atol 2e-2. Here each lane's own accumulators are carried, before any cross-lane reduction, so the
additions happen in the single-pass order.

The sandwich kernel follows the fixed summation order of `reduce_row.comp` and rounds to bf16 where the separate ops do.

| Check | Where | Result |
|---|---|---|
| Sandwich against separate ops: 12 widths 256..16384, rows 1/2/5, 3 scales, offsets 0/1, three wide-spread grids, sliced, transposed, zero inputs | lavapipe, Mesa 22.3.6 | 0 differing bits |
| Control: accumulator order changed in the first norm | same | fails |
| Control: accumulator order changed in the second norm | same | fails |
| Muse Glimmer forward, 4 layers, knob 0 and 1, against the separate norm modules; 8 fused nodes with knob 1, none with 0 | lavapipe | identical logits |
| K-slabs against the single pass: 2, 3, 5 and 8 slabs, rows 1..4 | lavapipe, 32-lane subgroups emulated in shared memory | 0 differing bits |
| Control: one accumulator not restored between slabs | same | 16 of 16 comparisons fail |
| Slab plan: tiles the input range, bounds every slab, the eight shapes of #813 | host | pass |
| Default GEMV SPIR-V before and after the edit | glslc 2023.2 -O | identical |

Each parity test also checks the dispatched kernel and the dispatch count, so a silent fallback fails.

The emulated run is a scratch copy of `exl3_gemv_mr.comp` with the subgroup builtins and `subgroupShuffleXor` replaced by
shared memory. It matches the double-precision host reference to 1.1e-7. It tests the slab arithmetic, offsets and
hand-off. It does not test the shipped SPIR-V on a 32-lane device. The doctest `exl3 gemv mr kslab is bit-exact against
the single pass` does that where the device qualifies; on this Mesa version it skips itself.

## Suites, same toolchain, against main 2eb63325f

| Suite | main | branch |
|---|---|---|
| `omarchy_fast_ops_tests` | 74 of 77 | 76 of 79, the same 3 failures (gated-delta VJP cases) |
| `omarchy_capability_sim_tests`, 20 profiles | 5 profiles fail | the same 5 with the same cases |
| `omarchy_reduce_row_tests` | not run | 8 of 8 |
| `tests/test_muse_glimmer.py` | not run | 40 of 40 |

## Will K-slabs help here?

Doubtful with the current kernel (inference, not a measurement). The upstream step is 620 to 539 GB/s, on a kernel that
saturates memory. `receipts/2026-12-13-w8Y-exl3-ksplit.md` has our single pass on an RX 9070 at 795 us for an 8.4 MB
trellis, about 10 GB/s, and about 21 GB/s with a 32-way K-split. A wide lm_head launches many more workgroups than that
shape, so its rate will be higher, but a kernel limited by decode arithmetic does not reach the TLB limit.

## Next: the timing runs

Acceptance was written down before any GPU run.

    python3 scripts/exl3_kslab_ab_bench.py --out kslab.json
    python3 scripts/rms_norm_sandwich_ab_bench.py --out sandwich.json

- K-slabs become the RADV GFX1201 default if the median is at least 3% faster at two of the three shapes above 600 MiB, no
  shape is more than 1% slower, and the controls at or below 600 MiB stay within 1%.
- The sandwich kernel becomes the default if its median is not slower at any of 1, 8, 64, 512 and 2048 rows at width 6656.

Both scripts count the compute dispatches of each arm (`scripts/ab_dispatch_census.py`) and stop if an arm did not run
what it claims: one dispatch per call for the single pass, one per slab for K-slabs, one per boundary for the sandwich
kernel and more for the separate ops. Without the count, an arm that fell back gave 0 differing bits and a delta that
was only noise. Run the K-slab script with `MLX_OMARCHY_EXL3_MR_KSPLIT` unset.
