# GDN prefill recur8 (8-lane SIMD) — ABBA receipt

Port of llama.cpp#33645 lanes_8 scheme: each 32-lane subgroup carries
four 128-wide state rows at 8 lanes/row, 16 f32 state elements per lane
as vec4s, kv/o reductions via 3 XOR shuffles (masks 4,2,1) inside each
8-lane row group.

- Source commit: `8d6f5017e` (`w85/gdn-recur8-prefill`)
- Kernel: `GatedDeltaPrefillRecur8BF16` (id 1092), grid `(Hv, Dv/16)`,
  128-thread workgroup = 4 subgroups = 16 state rows
- Route gate: maskless + `MLX_OMARCHY_GDN_RECUR8` unset-or-true +
  `T >= 128` + `Dv % 16 == 0` + `VK_SUBGROUP_FEATURE_SHUFFLE_BIT` +
  16B-aligned state offsets; else recur32
- Chip: Apple M1 Max (16-inch), Omarchy Linux, kernel
  7.3.0-2-20261110.1-lab-ARCH, Honeykrisp/Borealis Vulkan (asahi ICD),
  subgroup size 32

## Tests

`omarchy_gdn_maskless_correctness_tests` on-device: new cases
"GDN recur8 lanes_8 route matches fp64 reference" (T sweep
127/128/129/192/352/512/519 x rep 1-3, nonzero h0; T=127 exercises the
recur32 fallback leg) and "GDN recur8 disabled falls back to recur32
unchanged" pass; full suite unchanged otherwise.

## ABBA (matched, interleaved, one process per leg)

`abba.sh` in this directory; 5 BABA pairs per T on a single GPU-turn
window. Arm A = recur8 (`MLX_OMARCHY_GDN_RECUR8=1`), arm B = recur32
(`=0`), both with `MLX_OMARCHY_GDN_RECUR32=1`. Operand contract: B=1,
scalar f32 g `[1,T,Hv]`, bf16 q/k/v/beta, f32 h0 `[1,Hv,128,128]`,
Hv=16, maskless.

| T | recur8 med ms/call | recur32 med ms/call | speedup |
|---|---|---|---|
| 128 | 0.582 | 0.574 | 0.99x |
| 512 | 1.430 | 1.542 | 1.08x |
| 2048 | 4.976 | 5.570 | 1.12x |
| 4096 | 9.761 | 11.052 | 1.13x |

n=10 per arm per T; mean/median agree within noise. Dispatch trace:
arm A emits kernel 1092 with gx=16 gy=8; arm B emits the recur32 kernel.

Note: the first queued run exited nonzero inside the guard window
(foreign GPU contention during teardown); the run above is the clean
repeat under the host GPU lock. Upstream's larger win (1.5-3.3x on M5
Metal) does not transfer 1:1 to Honeykrisp on M1 Max; the measured gain
here is a consistent ~8-13% at T>=512, neutral at T=128.
