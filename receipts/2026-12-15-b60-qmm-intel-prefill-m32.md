# Intel prefill QMM TILE_M=32 twin — B60 ABBA receipt (w86, 2026-12-15)

Branch w86/intel-prefill-m32 @ d954c1510b. New kernel twin
`qmm_intel_bf16_m32` (-DTILE_M=32): each 64-lane workgroup owns 2x8-row
blocks (BPS=2, acc[2][NB]) so weights stream once per 32 output rows —
halves grid.y passes over the weight tensor where matrix_m%32==0.
Pick: primitives.cpp selects M32 when (matrix_m%32==0) unless
MLX_OMARCHY_QMM_INTEL_M32=0.

## ABBA (jw16 Arc Pro B60, Intel ICD pinned, GPU lock held)
Qwen3.8-9B-mlx-4Bit, prompt 512, warmup 4, 16 measured tokens,
profile_decode_driver.py, 4 pairs A=M16(env-off) / B=M32(default):

| leg | first-window | QmmPrefill kernel GPU ms | tok sha |
|-----|--------------|--------------------------|---------|
| A   | 2410-2423ms  | IntelBF16   49.3ms n=3402 | 0e6b04c1cf |
| B   | 2003-2011ms  | IntelBF16M32 31.5ms n=3402 | 0e6b04c1cf |

- Kernel GPU time: 49.3 -> 31.5 ms = **-36.2%** on the prefill matmul,
  identical dispatch count n=3402, 4/4 ABBA pairs identical.
- First-token window (prompt+first tok): ~2.41s -> ~2.01s (**-17%**).
- Decode tok/s unchanged (~31 ms/tok both arms) - out of scope as expected.
- Token parity: all 8 legs sha 0e6b04c1cf (0-ULP end-to-end).
- Steady-state kernels identical except the twin name swap
  (Coopmat16XeBF16 9.3ms n=486 and GatedDeltaPrefillBF16 7.5ms n=384
  unchanged every leg).

Limit: pick only fires matrix_m%32==0 (m=48 prompt stays on M16;
m>=64 prompts benefit). Env opt-out MLX_OMARCHY_QMM_INTEL_M32=0.
Tests: tests/test_qmm_intel_prefill_m32.py 3/3 source-grep pins;
both variants compile via glslc -target-env=vulkan1.3 -DTILE_M=32/16.
