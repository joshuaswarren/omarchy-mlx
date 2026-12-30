# G13C: load the GDN decode conv taps in one burst, bit-identical

2026-12-23. Apple M1 Max (G13C C0), kernel 7.3.0-6-2-egpu-ARCH, mesa-aurora
1:26.3.0_devel.20261201.234660.a47a8a6766b-1 (`libvulkan_asahi.so` sha256
`d85408e6...`), shaders built with glslc 2026.3. Base `71db8e8a4`, measured
build `7e7cb5099` (`cf7cd3e84` after a rebase onto `29fcbe5af`, a docs commit;
same shader bytes). The commits after it change a test, the flag table and the
default on M1 (G13G), not the shader or the M1 Max route.

## Problem

Qwen3.8-9B and 27B have more value heads than key heads and a bf16 `A_log`. On
G13 their GDN decode step runs `GatedDeltaDecodeConvNormBF16PfGqa`. Its conv
loop reads one of two buffers per tap:

    float value = tap < km1 ? load(conv_state) : load(conv_x);
    accumulator += value * load(conv_w);

Each value load sits behind a branch, so the compiler waits for it before it
issues the next load. A thread makes 24 round trips for q, k and v, then nine
more to copy the conv state it has just read.

## Change

`-DGDN_CONV_BURST4` builds the same shader with the four taps written out. All
taps of q, k and v load together. The conv carry-out stores the words already
held. The state walk, the norms and the gates are unchanged.

| Compiled for G13G | Loop | Burst |
|---|---:|---:|
| Device loads | 188 | 92 |
| Waits | 188 | 79 |
| Instructions | 2577 | 1810 |
| 16-bit registers | 87 | 95 |
| Spills | 0 | 0 |

On the M1 Max the driver reports 2545 and 1838 instructions, 103 and 111
registers, no spills.

## Bits

The fma chain is the loop's, in tap order, from +0.0. A product of two bf16
values is exact in f32, so contraction cannot change the sum.

The start value matters. With `fma(a, b, 0.0)` as the first step, Mesa drops
the zero and four -0.0 products sum to -0.0, where the loop gives +0.0. A
`precise a * b + 0.0` is dropped too. The shader takes its zero from
`lhs_size - 3`, which is 0 for four taps and unknown to the compiler. The final
outputs did not show the difference. A build that writes out the raw conv words
did.

Checked on the M1 Max, 16 key heads with 16, 32 and 48 value heads, bf16 and
f32 `A_log`, 4 seeds, 24 layers: outputs, state, conv state and raw conv words
have no mismatch. Inputs include tap sums that cancel, signed zeros,
subnormals, infinity and NaN. Three broken builds (two taps swapped, the zero
lost, a wrong carry-out row) are rejected.

## Kernel timing

One command buffer per sample: 20 passes over 24 separate layer buffers.
Palindromic order, two processes, submit-to-fence wall time per dispatch. The
loop build runs twice as a noise control. Raw samples: `results.json`.

| Heads (key, value) | Loop | Burst | Change | Samples faster | Loop again |
|---|---:|---:|---:|---:|---:|
| 16, 32 run 1 | 38.35 us | 30.59 us | -20.2% | 80/80 | +0.2% |
| 16, 32 run 2 | 38.62 us | 30.68 us | -20.6% | 80/80 | -0.4% |
| 16, 48 run 1 | 47.44 us | 40.35 us | -14.9% | 40/40 | -0.4% |
| 16, 48 run 2 | 47.50 us | 40.48 us | -14.8% | 40/40 | -0.2% |

`results.json` also has `burst_walk32`: the burst plus the 32-word state walks
the equal-head models use. It is 9 to 11 percent faster than the burst at 32
value heads and 10 to 11 percent slower at 48. It is not part of this change.

## Model decode

Qwen3.8-9B-mlx-4Bit (`model.safetensors` sha256 `b2c47ca5...`), 144 greedy
tokens, first 16 steps skipped. One process, one set of weights, the flag
switched between generations: 12 A B B A blocks and 6 null blocks.

| | Median | p10 | p90 | Pairs faster |
|---|---:|---:|---:|---:|
| Burst against loop | +1.43% | +1.09% | +1.60% | 24/24 |
| Loop against loop | -0.13% | -0.31% | +0.16% | 4/12 |

16.09 ms a token becomes 15.88 (62.1 to 63.0 tok/s). Token ids are identical in
every leg. A dispatch trace of 32 tokens shows 792 dispatches of the loop
kernel in one arm and 792 of the burst kernel in the other.

The host was idle (0.34 runnable threads before the run), no compiler ran,
governor `performance`, battery 33.9 C, no GPU timeout during the run.

## Replay

    S=overlay/mlx/backend/omarchy/shaders/gated_delta_decode_perrow_pf.comp
    D="-DQKV_BF16=1 -DGDN_CONV_FUSED=1 -DGDN_NORM_FUSED=1 -DGDN_NATIVE_GQA_INDEX=1"
    glslc -O --target-env=vulkan1.3 $D $S -o loop.spv
    glslc -O --target-env=vulkan1.3 $D -DGDN_CONV_BURST4=1 $S -o burst.spv
    cc -O2 gdn_perrow_decode_bench.c -lvulkan -o bench
    flock /tmp/m1-gpu.lock ./bench 32 16 8 40 loop.spv burst.spv loop.spv
    flock /tmp/m1-gpu.lock python decode_abba.py --model MODEL_DIR --blocks 12 --null-blocks 6 --json out.json

SPIR-V sha256: loop `a375b22875bc9d11...`, burst `27e4ca14f2c11d0c...`, the
same in the standalone and the CMake build.

## Not measured

M1 (G13G) and M1 Pro keep the loop. Qwen3.8-27B was measured as a kernel, not
as a model.
