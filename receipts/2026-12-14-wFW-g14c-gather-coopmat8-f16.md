# G14C (M2 Max): f16 build of the coopmat8 sorted-expert gather tile

Branch `wFW/g14c-gather-coopmat8-f16` (stacked on #2409). Wheel
`mlx-omarchy 0.32.4.dev202612142015+d923635` (provenance `verified=match`,
`libmlx.so=sha256:dbdaf49e53cb77eb`). The production sources at the PR head match d923635; the
rebase onto #2409 only brought receipt commits. Device: Apple M2 Max (G14C B1), Honeykrisp
Vulkan ICD. Author-Model: anthropic/claude-opus-5-5 (lane wFW).

## Finding

#2409 put bf16 sorted-expert MoE prefill on `GatherQmmTileAffineCoopmat8BF16` for G14C.
Checkpoints with f16 scales stayed on the per-row `GatherQmmQ4W2R4S8F16` /
`GatherQmmQ8W4R4S8F16` decode kernels. Qwen1.5-MoE-A2.7B-Chat-4bit is one of them: it ran at
600 tok/s pf512, against 920 tok/s for the same model cast to bf16 on #2409. The tile had no
f16 build.

## Change

- `shaders/gather_qmm_tile_affine_coopmat8.comp` (renamed from `..._bf16.comp`) takes
  `-DUSE_FP16`. The flag changes only the element type, the scale/bias decode
  (`unpackHalf2x16`), the 16-bit pack (`packHalf2x16`) and the output store. Every index,
  load and drain is shared.
- The bf16 build compiles to the same SPIR-V instructions as before. `glslc -O`: the only
  disassembly difference is one `OpName` (`bf16_load` -> `param_load`).
- `GatherQmmTileAffineCoopmat8F16` is appended before `Count`. It is gated on
  `{F16, F16, F32}` 8x8x8 coopmat (`cooperative_matrix_f16_8`) and `shader_float16`. It is
  default on only on G14C, via `gather_qmm_tile_coopmat8_f16_default_part`, with the G14C
  floor of 24 rows/expert from #2409.
- The `fused_chain` SwiGLU-fold prediction yields to the f16 build the same way it yields to
  the bf16 build.
- `MLX_OMARCHY_GATHER_QMM_COOPMAT8=0` turns off both builds.

## Tests on the M2 Max (wheel d923635)

- `tests/test_gather_qmm_coopmat8.py`:
  - Default env: 5 tests OK (1 skip, the forced-only q5 case).
  - `MLX_OMARCHY_GATHER_QMM_COOPMAT8=1`: 5/5 OK.
- New f16 case: q4/q8, g32/64/128, ragged runs, broadcast x, and a 32 rows/expert case, all
  against a float64 reference.
- Trace check:
  - Forced: the f16 test dispatched `GatherQmmTileAffineCoopmat8F16` 6 times, once per case.
  - Default: only the 32 rows/expert case took it, 1 dispatch.

## Op-level 4-pair interleaved ABBA (f16, default vs `COOPMAT8=0`, same wheel)

Fresh process per leg, 2 warm-ups, median of 9 calls. The order alternates old,new / new,old.
The kernel comes from `MLX_OMARCHY_TRACE_DISPATCH` after timing. Output sha was identical
across all 4 legs of each arm.

| case | old kernel, median | new kernel, median | speedup | paired wins |
|---|---|---|---|---|
| Qwen4-35B gate/up rpe8 (pf128) | Q4W2R4S8F16 1416.4 us | Q4W2R4S8F16 1421.2 us | 1.00x | 1/4 |
| Qwen4-35B gate/up rpe16 (pf256) | Q4W2R4S8F16 2556.1 us | Q4W2R4S8F16 2560.5 us | 1.00x | 1/4 |
| Qwen4-35B gate/up rpe24 (pf384) | Q4W2R4S8F16 3694.0 us | Coopmat8F16 3246.2 us | 1.14x | 4/4 |
| Qwen4-35B gate/up rpe32 (pf512) | Q4W2R4S8F16 5004.6 us | Coopmat8F16 3645.4 us | 1.37x | 4/4 |
| Qwen4-35B gate/up rpe64 (pf1024) | Q4W2R4S8F16 9534.5 us | Coopmat8F16 4861.7 us | 1.96x | 4/4 |
| Qwen4-35B down rpe64 (pf1024) | Q4W2R4S8F16 13124.3 us | Coopmat8F16 4529.0 us | 2.90x | 4/4 |
| Qwen4-35B Q8 gate/up rpe64 | Q8W4R4S8F16 9894.1 us | Coopmat8F16 6963.0 us | 1.42x | 4/4 |
| Qwen1.5-MoE gate/up rpe34 (pf512) | Q4W2R4S8F16 6644.1 us | Coopmat8F16 4208.1 us | 1.58x | 4/4 |
| Qwen1.5-MoE down rpe34 (pf512) | Q4W2R4S8F16 7571.9 us | Coopmat8F16 4067.6 us | 1.86x | 4/4 |
| Qwen1.5-MoE gate/up rpe12 (pf180) | Q4W2R4S8F16 2501.1 us | Q4W2R4S8F16 2494.5 us | 1.00x | 3/4 |
| Mixtral Q4 g64 rpe128 | Q4W2R4S8F16 17673.5 us | Coopmat8F16 7538.1 us | 2.34x | 4/4 |
| Mixtral Q4 g32 rpe128 | Q4W2R4S8F16 18022.8 us | Coopmat8F16 7535.4 us | 2.39x | 4/4 |
| Mixtral Q4 g128 rpe128 | Q4W2R4S8F16 17627.6 us | Coopmat8F16 7521.1 us | 2.34x | 4/4 |
| Mixtral Q8 g64 rpe128 | Q8W4R4S8F16 42293.2 us | Coopmat8F16 10944.0 us | 3.86x | 4/4 |

Admitted shapes: 44/44 paired wins, 1.14x-3.86x. Shapes below the floor keep the old kernel
and produce the same output bytes.

## Numerics

This is not a 0-ULP change, and the tile is less accurate than the per-row route. The tile
rounds each dequantized weight to f16 before the 8x8x8 coopmat multiply. The per-row kernel
keeps the dequantized weight in fp32.

The reference is float64, built from the stored f16 scale, bias and codes (weights
dequantized in float32). "Floor" is the exact answer rounded once to f16. `bias` is the mean
signed error.

| case | per-row max_abs / rms | tile max_abs / rms / bias | floor max_abs / rms |
|---|---|---|---|
| Qwen4-35B gate/up rpe64 | 0.0039075 / 0.0005857 | 0.0070811 / 0.0009244 / -2e-08 | 0.0039062 / 0.0005857 |
| Qwen4-35B down rpe64 | 0.0019533 / 0.0002928 | 0.0040057 / 0.0004624 / 3.3e-08 | 0.0019533 / 0.0002928 |
| Qwen1.5-MoE gate/up rpe34 | 0.0039061 / 0.0005862 | 0.0071062 / 0.0009253 / 1.3e-07 | 0.0039067 / 0.0005862 |
| Mixtral Q4 g64 rpe128 | 0.0078068 / 0.000831 | 0.011866 / 0.001309 / -6.7e-07 | 0.0078068 / 0.000831 |
| Mixtral Q8 g64 rpe128 | 0.0077655 / 0.0008299 | 0.013321 / 0.001714 / 7e-07 | 0.0077655 / 0.0008299 |

- The per-row route sits on the f16 rounding floor.
- The tile's rms error is 1.58x the floor on q4 and 2.07x on q8.
- Its max error is under one extra f16 ulp.
- The mean error is about zero, so the pack rounds to nearest, not toward zero. The extra
  error comes from rounding each weight to 16 bits; it is not biased.
- For comparison, the bf16 build (#2409) is 1.31x-1.38x its floor.

## End-to-end: Qwen1.5-MoE-A2.7B-Chat-4bit, native f16 (no cast)

- Prefill tokens are the same fixed English passage, repeated to length.
- Each leg is a fresh process. The order is K,N,N,K,K,N,N,K, where K =
  `MLX_OMARCHY_GATHER_QMM_COOPMAT8=0` (old) and N = an env var nothing reads (new).
- Each leg also generates 24 greedy tokens from each of 3 prompt offsets.

pf512 (3 timed prefills per leg, after 1 warm-up):

| leg | arm | tok/s |
|---|---|---|
| 1 | old | 590.0, 599.9, 600.2 |
| 2 | new | 866.7, 897.9, 899.6 |
| 3 | new | 869.3, 898.3, 897.6 |
| 4 | old | 590.3, 601.0, 601.3 |
| 5 | old | 590.8, 600.9, 600.8 |
| 6 | new | 874.0, 899.7, 897.8 |
| 7 | new | 867.8, 897.3, 899.3 |
| 8 | old | 587.1, 600.0, 600.2 |

Median of leg medians: 600.4 -> 897.7 tok/s, **+49.5%**, 4/4 paired wins. Greedy digests
`a7bb2f9492f4 / 0df684710349 / c81b2c1c3d74` were identical on all 8 legs.

pf2048 (2 timed prefills per leg):

| leg | arm | tok/s |
|---|---|---|
| 1 | old | 550.1, 592.1 |
| 2 | new | 1044.1, 1058.0 |
| 3 | new | 1040.5, 1030.6 |
| 4 | old | 547.2, 521.1 |
| 5 | old | 548.4, 518.8 |
| 6 | new | 1048.8, 1062.1 |
| 7 | new | 1052.8, 1076.9 |
| 8 | old | 561.4, 588.3 |

Median of best-of-leg: 568.4 -> 1060.1 tok/s, **+86.5%**, 4/4 paired wins. The old legs vary
more at pf2048: the second sample is sometimes slower. Greedy digests
`7153606a7dab / c535758ec6d9 / 81f7e9d2b71b` were identical on all 8 legs.

Decode is unaffected: its `index_count` stays far below 24 rows per expert.

## Commands

- Op-level: `wfw_cm8_abba.py <checkout> d923635`, the f16 copy of the #2409 harness. It fails
  unless the installed wheel stamp is `+d923635`.
- Numerics: `wfw_cm8_err.py {bf16,f16}`, under `COOPMAT8=0` and under the default env.
- End-to-end: `wfw_q15_arms.sh` with `DT=f16`, run twice: `PF=512 REPS=3 GEN=24` and
  `PF=2048 REPS=2 GEN=24`.
