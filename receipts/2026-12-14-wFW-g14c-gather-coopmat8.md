# G14C (M2 Max): default the coopmat8 sorted-expert gather route at >= 24 rows/expert

Branch `wFW/g14c-gather-coopmat8`, wheel `mlx-omarchy 0.32.4.dev202612141929+9b32e83`
(provenance `verified=match`, `libmlx.so=sha256:251683e8ecc90412`). Device: Apple M2 Max
(G14C B1), Honeykrisp Vulkan ICD. Author-Model: anthropic/claude-opus-5-5 (lane wFW).

## Finding

On G14C, sorted-expert bf16 affine `GatherQMM` prefill (MoE SwitchLinear, `m == 1`,
`index_count >= 64`) ran the per-row decode kernels `GatherQmmQ4W2R4S8BF16` /
`GatherQmmQ8W4R4S8BF16` at 1.6-1.8 TF/s, while dense Q4 prefill on the same part runs
`QmmPrefillCoopmatSG4BF16X32FullNLdsPadK64FullM` at 7.3 TF/s. The existing
`GatherQmmTileAffineCoopmat8BF16` tile (8x8x8 bf16 coopmat) was gated to G16S only.
`GatherQmmTileAffineCoopmat16*` is not available on G14C (no 16x16x16 shapes; forcing it
falls back to the same per-row kernel, identical sha).

## Change

- `device.h`: `gather_qmm_tile_coopmat8_default_part` admits `G14C`;
  new `gather_qmm_tile_coopmat8_min_rows_per_expert` returns 24 on G14C, 6 elsewhere
  (G16S unchanged).
- `primitives.cpp` gate and the `fused_chain.cpp` SwiGLU-fold prediction both call the
  helper (one decision, one place).
- Kill switch: `MLX_OMARCHY_GATHER_QMM_COOPMAT8=0`. `=1` still forces the route at
  `index_count >= 16` for tests.
- `test_matmul_family.cpp`: part gate, row floors, and env overrides.

## Row-floor sweep (forced `=1` vs default, 3-5 iters, single process each)

| rows/expert | Qwen4-35B gate/up (K2048 N512) | Qwen1.5-MoE gate/up (K2048 N1408) |
|---|---|---|
| 6 | 2.47 -> 3.46 ms (0.71x) | 2.81 -> 3.46 ms (0.81x) |
| 8.5 | - | 2.68 -> 3.84 ms (0.70x) |
| 12 | 2.86 -> 3.63 ms (0.79x) | 3.35 -> 3.85 ms (0.87x) |
| 16 | 2.92-3.19 -> 3.27-3.29 ms (0.89-0.97x) | 3.71-3.74 -> 3.64-3.74 ms (1.00x) |
| 24 | 4.10-4.12 -> 3.73-3.77 ms (1.10x) | 5.19-5.24 -> 4.23-4.37 ms (1.20-1.24x) |
| 32 | 5.54-5.55 -> 3.82-3.89 ms (1.43-1.45x) | - |

Floor set to 24: the first measured point that wins on both shapes.

## Op-level 4-pair interleaved ABBA (default vs `COOPMAT8=0`, same wheel)

Each leg is a fresh process: 2 warm-ups, median of 9 timed calls. Order old,new / new,old
alternates per pair. Kernel from `MLX_OMARCHY_TRACE_DISPATCH` taken after timing. Output sha
was identical across all 4 legs of each arm. The `max_abs` column was measured against
`dequantize(w) @ x` with the weights dequantized in bf16. That reference rounds the weights the
same way the tile does, so it favors the tile. Do not read it as an accuracy ranking; the
Numerics section below uses an unrounded reference.

| case | old kernel, median | new kernel, median | speedup | paired wins | max_abs old / new |
|---|---|---|---|---|---|
| Qwen4-35B gate/up rpe8 (pf128) | W2R4S8BF16 1550.7 us | W2R4S8BF16 1553.7 us | 1.00x | 2/4 | 0.03988 / 0.03988 |
| Qwen4-35B gate/up rpe16 (pf256) | W2R4S8BF16 2830.7 us | W2R4S8BF16 2815.0 us | 1.01x | 4/4 | 0.04073 / 0.04073 |
| Qwen4-35B gate/up rpe24 (pf384) | W2R4S8BF16 4106.3 us | Coopmat8BF16 3510.9 us | 1.17x | 4/4 | 0.04364 / 0.03125 |
| Qwen4-35B gate/up rpe32 (pf512) | W2R4S8BF16 5532.9 us | Coopmat8BF16 3845.1 us | 1.44x | 4/4 | 0.04349 / 0.03125 |
| Qwen4-35B gate/up rpe64 (pf1024) | W2R4S8BF16 10582.2 us | Coopmat8BF16 5287.0 us | 2.00x | 4/4 | 0.04608 / 0.03125 |
| Qwen4-35B down rpe64 (pf1024) | W2R4S8BF16 14577.6 us | Coopmat8BF16 4985.3 us | 2.92x | 4/4 | 0.02447 / 0.01563 |
| Qwen4-35B Q8 gate/up rpe64 | Q8W4R4S8BF16 10812.4 us | Coopmat8BF16 7337.6 us | 1.47x | 4/4 | 0.04492 / 0.03124 |
| Qwen1.5-MoE gate/up rpe34 (pf512) | W2R4S8BF16 7357.8 us | Coopmat8BF16 4579.5 us | 1.61x | 4/4 | 0.0495 / 0.03126 |
| Qwen1.5-MoE down rpe34 (pf512) | W2R4S8BF16 8380.7 us | Coopmat8BF16 4454.6 us | 1.88x | 4/4 | 0.0414 / 0.03125 |
| Qwen1.5-MoE gate/up rpe12 (pf180) | W2R4S8BF16 2744.5 us | W2R4S8BF16 2752.8 us | 1.00x | 1/4 | 0.04453 / 0.04453 |
| Mixtral Q4 g64 rpe128 | W2R4S8BF16 19566.0 us | Coopmat8BF16 8269.0 us | 2.37x | 4/4 | 0.07056 / 0.06228 |
| Mixtral Q4 g32 rpe128 | W2R4S8BF16 19757.9 us | Coopmat8BF16 8268.3 us | 2.39x | 4/4 | 0.07199 / 0.06236 |
| Mixtral Q4 g128 rpe128 | W2R4S8BF16 19505.3 us | Coopmat8BF16 8271.2 us | 2.36x | 4/4 | 0.07439 / 0.06249 |
| Mixtral Q8 g64 rpe128 | Q8W4R4S8BF16 42154.9 us | Coopmat8BF16 11528.6 us | 3.66x | 4/4 | 0.07113 / 0.06234 |

Admitted shapes: 44/44 paired wins, 1.17x-3.66x. Shapes below the floor keep the old
kernel and the same output bytes (old sha == new sha by construction, same kernel).

## Numerics (corrected)

This is not a 0-ULP change, and the tile is less accurate than the per-row route. The per-row
kernel dequantizes `scale * q + bias` in fp32 and feeds that value straight into an fp32 dot
product. The tile rounds each dequantized weight to bf16 before the 8x8x8 coopmat multiply,
which is the same choice the G16S build of this route already makes.

Measured against a float64 reference built from the stored scale, bias and codes (weights
dequantized in float32, so no 16-bit rounding), with the "floor" being the exact answer
rounded once to bf16:

| case | per-row max_abs / rms | tile max_abs / rms | floor max_abs / rms |
|---|---|---|---|
| Qwen4-35B gate/up rpe64 | 0.031249 / 0.004685 | 0.04415 / 0.006141 | 0.031249 / 0.004685 |
| Qwen4-35B down rpe64 | 0.015625 / 0.002343 | 0.024236 / 0.00307 | 0.015625 / 0.002343 |
| Qwen1.5-MoE gate/up rpe34 | 0.031248 / 0.004686 | 0.042253 / 0.006142 | 0.031248 / 0.004686 |
| Mixtral Q4 g64 rpe128 | 0.062452 / 0.006647 | 0.071171 / 0.0087 | 0.062452 / 0.006647 |
| Mixtral Q8 g64 rpe128 | 0.062443 / 0.006642 | 0.068712 / 0.009176 | 0.062443 / 0.006642 |

The per-row route sits on the rounding floor. The tile's rms error is 1.31x-1.38x the floor,
and its max error is under one extra bf16 ulp. The end-to-end greedy digests below match on
every leg. This is the tolerance contract the G16S build of this tile already ships under;
reviewers decide whether it is acceptable for G14C.

## End-to-end: Qwen1.5-MoE-A2.7B-Chat-4bit, bf16 (`model.set_dtype(bfloat16)`)

The checkpoint stores float16 scales; casting to bf16 puts the model on the bf16 MoE route
this change targets. Prefill tokens are a fixed natural-English passage, tokenized and
repeated to length. Each arm is a fresh process; order K,N,N,K,K,N,N,K. Greedy: 24 tokens
from 3 prompt offsets (0, 97, 211) per leg.

pf512 (3 timed prefills per leg, after 1 warm-up):

| leg | arm | tok/s |
|---|---|---|
| 1 | old | 624.3, 634.7, 634.0 |
| 2 | new | 902.1, 918.8, 921.0 |
| 3 | new | 896.0, 921.2, 921.8 |
| 4 | old | 625.5, 633.3, 634.0 |
| 5 | old | 626.7, 634.3, 633.6 |
| 6 | new | 900.6, 920.5, 920.9 |
| 7 | new | 900.5, 916.6, 921.1 |
| 8 | old | 626.5, 634.2, 634.0 |

Leg medians: old 634.0/633.3/633.6/634.0, new 918.8/921.2/920.5/916.6. **+45.1%** (median
of leg medians 633.8 -> 919.7 tok/s), 4/4 paired wins. Greedy digests
`a7bb2f9492f4 / 0df684710349 / c81b2c1c3d74` identical on all 8 legs.

pf2048 (2 timed prefills per leg):

| leg | arm | tok/s |
|---|---|---|
| 1 | old | 652.2, 659.8 |
| 2 | new | 1168.8, 1195.5 |
| 3 | new | 1173.2, 1192.8 |
| 4 | old | 649.1, 604.6 |
| 5 | old | 643.1, 601.0 |
| 6 | new | 1167.6, 1191.9 |
| 7 | new | 1169.6, 1196.1 |
| 8 | old | 654.7, 660.6 |

Best-of-leg (two old legs had one slow sample, so the best sample is the fairer
comparison): old 659.8/649.1/643.1/660.6, new 1195.5/1192.8/1191.9/1196.1. **+82.5%**
(median 654.5 -> 1194.2 tok/s), 4/4 paired wins. Greedy digests
`7153606a7dab / c535758ec6d9 / 81f7e9d2b71b` identical on all 8 legs.

Native float16 checkpoint (no cast), one pair: 600.6 vs 599.1 tok/s, same greedy digests;
the coopmat8 tile is bf16-only, so f16 models keep their route.

Decode is unaffected: decode `index_count` (tokens x top_k) stays far below 24 x experts.

## Commands

- Op-level: `python3 wfw_cm8_abba.py <checkout> 9b32e83` (fails unless the installed
  wheel stamp is `+9b32e83`).
- End-to-end: `wfw_q15_arms.sh` with `PF=512 REPS=3 GEN=24` and `PF=2048 REPS=2 GEN=24`,
  arms `MLX_OMARCHY_GATHER_QMM_COOPMAT8=0` (old) and an inert env (new).
