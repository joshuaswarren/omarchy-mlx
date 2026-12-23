# G18G: residual-add -> rms_norm epilogue fold, bit-exact on the R2S8W2Vec mirror

Lab host: M6 Mini, kernel `7.3.0-m6-union+`, boot `28cb0ae9`.
GPU1 = `Apple M6 (G18G B1)`, driverName Borealis,
driverInfo `Mesa 26.3.0-devel (git-3f330c9770)`, apiVersion 1.4.363,
deviceUUID `e77e0a47-430f-9687-2a0b-e83fb722bff1`.
mlx build: wheel stamp `0.32.4.dev202612110517+13c8597e5` with a locally
relinked `libmlx.so` (on-disk sha256
`c6bd91a023686f0f5fc2f4d90d220c4fbb2065373a47dc0bb07826b077dffaba`;
`scripts/mlx_provenance.py` correctly reports `verified: mismatch`
because the shared object was rebuilt in place from `.work` @
`13c8597e5` plus this change's overlay diff).
mlx-lm pinned `94cdcae`. Model `mlx-community/Qwen3-4B-Instruct-2507-4bit`
(Q4, hidden 2560, fused `[2560x9728]` down-proj / `[2560x2560]` o-proj
fold sites).

## Prior state

`qmm_residual_norm_enabled` admitted norm width 2560 on
G13C/G13D/G13G/G14C/G16S and non-unified-memory devices — not G18G —
so decode ran a standalone `FastRmsNormAppleBF16` (kernel 508) after
each `residual + qmm` add.

## Engagement

`MLX_OMARCHY_QMM_RESIDUAL_NORM=1` on G18G with 2560 admitted, one
decode token (dispatch census, `w95-resnorm-census2.log`):

- kernel 508 `FastRmsNormAppleBF16`: 649 -> 1 (only the final model
  norm remains unfused)
- kernel 797 `QmmVecQ4ResNormBF16R2S8W2Vec` (Apple-mirror epilogue):
  0 -> 648
- kernel 823 (Multi GEMV): 972 -> 324
- total dispatches: 2987 -> 2339

## Bit-exactness failures found and fixed

Two independent defects, both required for 0-ULP logits:

1. **Kernel pick.** The fast-variant upgrade chain picked
   `QmmVecQ4ResNormBF16R2S10W2VecFast` (kernel 831) on G18G: its
   epilogue reduces over 320 threads x 8 elements, while the standalone
   is 256 x 10 — different association, so per-step logit diffs
   0.125..0.31 vs the composed fallback. The pick now refuses the
   fast-variant upgrade on G18G and keeps the plain `R2S8W2Vec` mirror
   (documented bit-for-bit vs `FastRmsNormAppleBF16`), and G18G is
   removed from `qmm_resnorm_d2560_r2s10_default_part` (the entry was
   speculative — the fold was never admitted on G18G to reach it).

2. **mean_square contraction.** With the mirror picked, a single 1-ulp
   bf16 logit diff remained at layer-18 post-attention norm output
   index 490 (true fp64 value 0.19970702457, exactly the midpoint
   between bf16 0.19921875 and 0.20019531). Instrumented dumps
   (`floatBitsToUint` of `s_resnorm_partial[0]` into output words)
   showed `total_sq` bit-identical between the standalone and the
   epilogue (2886.880859375) but `norm` differing by 1 f32 ulp
   (0.941684365272522 vs 0.9416844248771667) with identical
   `inversesqrt` operands. Root cause: the standalone's
   `total/row_length + eps` **contracts to `fma(total, fl(1/2560), eps)`**
   (one rounding) in its module; the epilogue module compiled div+add
   separately, giving a 1-ulp different `mean_square` — only visible on
   non-dyadic widths (2560 = 5*512; 2048/4096 divide exactly).
   `1.0f/sqrt` is not a substitute for `inversesqrt` either (double
   rounding; diverged on ~15/40 random trials both directions). The
   The contraction is a codegen property that may differ across the
   drivers other admitted parts run, so the fma form is **scoped to
   G18G**: the resnorm dispatch sets `params.flags` bit 27
   (`0x8000000u`) when `device_name` contains `G18G`, and all seven
   Apple-mirror epilogue sites in `qmm_vec.comp` keep the original
   `total/row_length + eps` form unless the flag is set. Other parts'
   verified output is bit-identical to before this change.

   With the flag armed: **0 real diffs across 102,400 output elements**
   (40 randomized fold-vs-composed trials at both real fold shapes,
   K=2560 and K=9728 -> N=2560), including the layer-18 boundary
   element, and **0.0 max logit diff over a 24-step greedy decode**
   re-verified on the flag-scoped build.

   The same `mean_square + eps` pattern remains in the fn_tree /
   rope-epi sites (`qmm_vec.comp` ~2413, ~3383, ~5209); those mirror
   different standalones whose contraction was not verified and are
   left unchanged.

## Results

Parity probe (`/tmp/w95_resnorm_parity.py`): Qwen3-4B-4bit, 11-token
prefill + 24 greedy decode steps, fp32 logits, env off vs on as two
processes on the fixed build — **max logit diff 0.0 at all 24 steps,
0 token divergences**.

E2E ABBA (`g18g_4b_abba.py`, ctx=512, gen=64, 5 interleaved pairs on
one wheel, token ids compared): `resnorm_on` mean 35.59 gen tok/s vs
`resnorm_off` 34.37 -> **+3.56%**, B>A in 5/5 pairs, identical greedy
ids `fb4655112e59e156` on every arm
(`w95-resnorm-sweep-v2.log`; an earlier 5-pair run pre-FMA-fix scored
+2.87% with the same ids). Re-run on the shipped flag-scoped build
(bit 27): `resnorm_on` 35.22 vs `resnorm_off` 34.20 -> **+2.97%**,
5/5 pairs, identical ids (`w95-resnorm-sweep-v3.log`).

## Packaged-ICD leg

The header measurements ran under the system ICD
(`VK_ICD_FILENAMES` override, `git-3f330c9770`); the wheel's default
on this host is the packaged ICD (`icd_source: packaged`,
`icd_path /usr/lib/omarchy-mlx/vulkan/honeykrisp_icd.aarch64.json`,
driverInfo `Mesa 26.3.0-devel (git-6f9c4c547a)`, `driver_sha
6f9c4c547a`). The parity probe and the 40-trial randomized
fold-vs-composed sweep were re-run with `VK_ICD_FILENAMES` /
`VK_DRIVER_FILES` unset on the flag-scoped build:

- 24-step greedy decode logits: **max diff 0.0** (24 x 151936 fp32)
- 40-trial randomized sweep, K=2560 and K=9728 -> N=2560:
  **0 bit diffs / 102,400 elements**

The packaged driver contracts the standalone's mean_square the same
way, so bit 27 mirrors the standalone on both Borealis builds on this
host.

## Test

`test_fused_chain.cpp` "qmm residual norm default" gains the G18G
2560 admission + 1024 refusal checks (39/39 assertions pass on M6);
`test_qmm_geometry.cpp` flips the S10 part check so G18G is expected
to refuse `qmm_resnorm_d2560_r2s10_default_part`. Compiled and run
against `.work` @ `13c8597e5` + this diff.

Pre-existing unrelated failure on this box: `2x16kcont k768` reports
10 diffs / max_ulp 19 — the experimental KCONT fallback path, no
resnorm involvement, reproducible without this change.
