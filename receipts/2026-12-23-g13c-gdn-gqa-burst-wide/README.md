# G13C: 32-word state walks in the GDN conv burst while every value head has a core, bit-identical

2026-12-23. Apple M1 Max, 32 GPU cores (G13C C0), kernel 7.3.0-6-2-egpu-ARCH,
mesa-aurora 1:26.3.0_devel.20261201.234660.a47a8a6766b-1 (`libvulkan_asahi.so`
sha256 `d85408e6...`), shaders built with glslc 2026.3. Measured build
`c95649177`. The PR head has the same shader bytes, selection rule and dispatch
code for this kernel; it differs by a rebase onto `main`, comments and docs.

## Change

`GatedDeltaDecodeConvNormBF16PfGqaBurstWide` is the conv burst kernel with the
recurrent state walked 32 words at a time and no register tile
(`-DGDN_PF_WIDE=1 -DGDN_NO_STATE_TILE=1`). On G13C it is the default while value
heads <= GPU cores. Above that the plain burst stays. The decode step runs one
workgroup per value head, so up to that count every workgroup has a core to
itself.

`MLX_OMARCHY_GDN_CONV_BURST=0/1/2` selects loop, burst or wide.

## Bits

Measured on the M1 Max with the parity mode of the bench, the unit tests and the
model. Log: `validation.txt`.

- Final outputs and raw conv words are identical to the loop kernel at 16, 32
  and 48 value heads with 16 key heads, bf16 and f32
  `A_log` (flags 8 and 520), 4 seeds, 24 layers.
- Five deliberately broken builds are all rejected by the same check.
- GDN unit tests: 18 of 18 cases, one process each.
- Qwen3.8-9B greedy ids are identical for loop, burst, wide and the default, and
  a dispatch trace shows 792 dispatches of the selected kernel in each mode.

## Kernel timing against the burst

One command buffer per sample: 20 passes over 24 separate layer buffers.
Palindromic order, two processes, submit-to-fence wall time per dispatch. The
burst runs twice as a noise control. Limits fixed before the run: wide at least
3% faster at 16, 24 and 32 value heads, slower at 40, 48 and 64, noise within
1%. All met.

| Heads (key, value) | Burst | Wide | Change | Samples faster | Burst again |
|---|---:|---:|---:|---:|---:|
| 8, 16 run 1 | 27.56 us | 24.55 us | -10.9% | 40/40 | +0.1% |
| 8, 16 run 2 | 28.09 us | 24.58 us | -12.5% | 40/40 | +0.2% |
| 8, 24 run 1 | 28.86 us | 25.06 us | -13.2% | 40/40 | -0.1% |
| 8, 24 run 2 | 29.10 us | 25.12 us | -13.7% | 40/40 | -0.2% |
| 8, 32 run 1 | 30.30 us | 27.37 us | -9.7% | 40/40 | +0.1% |
| 8, 32 run 2 | 30.29 us | 27.29 us | -9.9% | 40/40 | +0.0% |
| 8, 40 run 1 | 39.72 us | 44.20 us | +11.3% | 0/40 | -0.5% |
| 8, 40 run 2 | 39.19 us | 43.78 us | +11.7% | 0/40 | -0.2% |
| 8, 48 run 1 | 40.20 us | 44.91 us | +11.7% | 0/40 | +0.0% |
| 8, 48 run 2 | 39.98 us | 44.95 us | +12.4% | 0/40 | -0.0% |
| 8, 64 run 1 | 42.02 us | 46.48 us | +10.6% | 0/40 | +0.1% |
| 8, 64 run 2 | 42.39 us | 46.51 us | +9.7% | 0/40 | -0.3% |

Qwen3.8-9B has 16 key heads. That size was timed earlier: 9 to 11 percent faster
at 32 value heads, 10 to 11 percent slower at 48
(`../2026-12-23-g13c-gdn-gqa-conv-burst`, `burst_walk32`).

## Model decode against the burst

Qwen3.8-9B-mlx-4Bit, 144 greedy tokens, first 16 steps skipped, one process, one
set of weights, the flag switched between generations in A B B A blocks. Null
blocks run the burst against itself. Block gain = (A1 + A2) / (B1 + B2) - 1 from
the median ms per token of each generation, with a 95% bootstrap interval of the
mean.

| Run | Status | Mean block gain | 95% interval | Blocks faster | Null blocks |
|---|---|---:|---:|---:|---:|
| 1 | missed its limit | +0.28% | +0.15 to +0.41 | 17/20 | +0.08% |
| 2 | void, not used | +0.38% | +0.32 to +0.45 | 39/40 | +0.03% |
| 3 | passed its limit | **+0.39%** | +0.36 to +0.42 | 40/40 | -0.07% |

Token ids are identical in all 520 generations. In run 3, 63.25 tok/s becomes
63.49 (1000 / median of the per-generation medians of each arm).

The three runs in full:

1. **Run 1 missed the limit fixed for it**: at least 34 of 40 single pairs
   faster. The script printed 31, from the mean ms per token of each
   generation. (Counted from medians it is 34; the verdict stays as printed.)
   No decode number was claimed from it.
2. **Run 2 is void.** In its last two minutes a paused model server on the same
   host went back to work. It computed on an external GPU, not on the M1 Max: its
   counters on the Apple GPU stayed at zero. The limit for runs 2 and 3 was fixed
   before run 2 and names a returning server as no data. (Corrected after the
   merge: the first version said that the server used the measured GPU.)
3. **Run 3 is the result.** Its limit was written after run 1 and before any
   new data: all tokens identical and the 95% interval of 40 fresh blocks above
   zero. Run 1 would have passed this limit too, so it does not count as
   evidence for it. No blocks were removed and nothing is pooled. By mean
   instead of median ms per token the gain is +0.37% (+0.31 to +0.43).

Host during run 3: load 0.49 at the start, no other GPU work, no compiler,
governor `performance`, battery 31.3 C, no GPU timeout.

## Replay

    S=overlay/mlx/backend/omarchy/shaders/gated_delta_decode_perrow_pf.comp
    D="-DQKV_BF16=1 -DGDN_CONV_FUSED=1 -DGDN_NORM_FUSED=1 -DGDN_NATIVE_GQA_INDEX=1 -DGDN_CONV_BURST4=1"
    glslc -O --target-env=vulkan1.3 $D $S -o burst.spv
    glslc -O --target-env=vulkan1.3 $D -DGDN_PF_WIDE=1 -DGDN_NO_STATE_TILE=1 $S -o wide.spv
    cc -O2 ../2026-12-23-g13c-gdn-gqa-conv-burst/gdn_perrow_decode_bench.c -lvulkan -o bench
    flock /tmp/m1-gpu.lock ./bench 32 8 8 20 burst.spv wide.spv burst.spv
    flock /tmp/m1-gpu.lock python decode_modes.py --model MODEL_DIR --a 1 --b 2 --blocks 40 --null-blocks 10 --json out.json
    python judge_confirm.py out.json 40 10

SPIR-V sha256: burst `27e4ca14f2c11d0c...`, wide `b3baaf6ba899f6df...`, the same
in the standalone and the CMake build. `results.json` has every kernel sample
and every generation of the three runs.

## Not measured

An M1 Max with 24 cores takes the wide kernel up to 24 value heads and the burst
above, by the same rule; only the 32-core part was timed. On M1 (G13G) both
kernels give identical bits and identical 9B tokens (`validation-m1.txt`), but
there is no timing, so M1 keeps the loop. M1 Pro was not tested and keeps it
too. Qwen3.8-27B (48 value heads) keeps the burst here.
