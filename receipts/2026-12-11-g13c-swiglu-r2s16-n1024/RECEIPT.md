# G13C dedicated SwiGLU: R2S16W2Fast at N % 1024 == 0 — ABBA receipt

The dedicated-SwiGLU decode chain picked R1 (R1S8W2, 8 cols/WG) before
the wide variants were consulted. On G13C that is correct for the
shapes the default was proven on (Qwen3-4B N=9728, not a multiple of
1024), but at N % 1024 == 0 the 32-col R2S16W2Fast launches exact full
waves and halves X L1 reads — a comparison never run on this chip.

Change: `dispatch_quantized_gemv_group` evaluates the R2S16 shape gate
(`swiglu_kernel == R2S8W2` AND `k % 512 == 0` AND `sw_n % 8 == 0` AND
512-thread capability AND `qmm_swiglu_r2s16_default_part(dev, sw_n)`)
before the R1 arm. `qmm_swiglu_r2s16_default_part` is G13C/G13D-only,
so no other chip moves; on G13C the gate fires strictly at
`sw_n % 1024 == 0`, so 9728 keeps R1S8W2 and `% 1216` shapes keep the
existing R1/R2S19 ordering. `MLX_OMARCHY_SWIGLU_R1=1` still forces R1;
`=0` reaches R2S16 exactly as before (that env pair is how the win was
first measured).

- Source commit: `b5971b817d` + `overlay/mlx/backend/omarchy/primitives.cpp`
  reorder (branch `w94/g13c-swiglu-r2s16-n1024`)
- Chip: Apple M1 Max (G13C C0, 16-inch), Omarchy Linux,
  kernel 7.3.0-6-2-egpu-ARCH, 64 GB
- Driver: Mesa 26.3.0-devel (git-a47a8a6766) Borealis, derived from
  Honeykrisp; ICD pinned `honeykrisp_icd.aarch64.json`,
  apiVersion 1.4.363, subgroup 32
- Model: Qwen3.8-9B-mlx-4Bit (hidden 4096, intermediate 12288, GDN
  hybrid); SwiGLU N=12288 → 384 WGs = 12.00 exact waves vs R1S8W2's
  1536 WGs = 48 waves
- Bit-identical by construction: same kernel family, fma order and
  epilogue math; `QmmVecQ4*` variants are 0-ULP interchangeable per
  their route comments.

## ABBA (matched, interleaved, one process per leg)

`abba.sh` in this directory; arms are two `libmlx.so` builds swapped in
and out of matched venvs (A = installed diag wheel `cc3c8fc`,
libmlx.so `e657411bc5e84103`; B = source build @ `b5971b817d` + this
patch, libmlx.so `2b3bb9f477f97c`). Provenance `verified=match` on both
sides; wheel stamps differ (`0.32.4.dev...+diag.cc3c8fc` vs `0.32.4`)
as required. bench_decode `--tokens 96 --temp 0 --raw-prompt`,
DEFER_TOKENS=0, iGPU-only via `VK_ICD_FILENAMES` under
`/tmp/m1-gpu.lock`. Raw legs in `receipt-abba.log`.

Qwen3.8-9B-4bit decode tok/s (A,B,B,A,B,A,A,B):

| pair | A stock | B patched | delta |
|---|---|---|---|
| 1 | 54.896 | 56.279 | +2.52% |
| 2 | 54.733 | 56.559 | +3.34% |
| 3 | 54.845 | 56.550 | +3.11% |
| 4 | 54.943 | 55.388 | +0.81% |

Medians: A 54.87 → B 56.41 = **+2.8% decode tok/s**, 4/4 pairs positive.
Identical `ids_sha256_16=d64d44860e7100f5` on all 8 legs (greedy,
temp=0) — bit-exact output.

Route verification (B arm, `MLX_OMARCHY_GPU_PROFILE`):
`QmmVecQ4SwigluBF16R2S16W2Fast` dispatches replace
`QmmVecQ4SwigluBF16R1S8W2` at 448 calls / grid 384; ResNorm and Multi
routes unchanged.

Regression guard — Qwen3-4B-Instruct-2507-4bit (N=9728, keeps R1S8W2
by gate): A 97.65/98.65/98.43/97.70 (med 98.04) vs B
97.68/98.56/98.80/98.75 (med 98.68) — parity within noise, identical
`ids_sha256_16=7ead5b1b71ee5ce3` on all 8 legs.

## Screen context (env-level, one leg each, profiler on except noted)

- `MLX_OMARCHY_SWIGLU_R1=0`: 44.24 vs 43.99 base (+0.6% under
  GPU_PROFILE overhead; route confirmed R2S16W2Fast) — promoted to the
  clean built-lib ABBA above.
- `MLX_OMARCHY_G14C_FAST_ONLY=1`: 43.95 (~0; swaps SwiGLU→R1S8W2Fast
  and ResNorm→non-Midsb) — not adopted.
- `MLX_OMARCHY_MULTI_4M_R2S15=0`: 53.86 vs ~54.9 base unprofiled —
  confirms the existing R2S15 default; no change.
