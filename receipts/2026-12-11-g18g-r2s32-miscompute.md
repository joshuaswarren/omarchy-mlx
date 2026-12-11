# G18G: QmmVecQ4MultiSubgroupBF16R2S32W2UpfrontFast miscomputes dense decode

Lab host: M6 Mini, kernel `7.3.0-m6-union+`, boot `28cb0ae9`.
GPU1 = `Apple M6 (G18G B1)`, driverName Borealis, apiVersion 1.4.363.
Packaged ICD `git-6f9c4c547a` (the box default; `icd_source=packaged`,
`caps.driver_sha=6f9c4c547a`).
mlx build: wheel `0.32.4.dev202612110517+13c8597e5`, head of
omarchy-mlx#2126 (the merged gather_qmm subgroup admission).
mlx-lm pinned `94cdcae`.

## Prior state

`qmm_multi_r2s32_default_part` already returned `false` for every
device; the kernel was reachable only through `MLX_OMARCHY_MULTI_R2S32=1`
while the S32 shader is under bisect (the comment records the
deterministic-garbage falsification on Qwen3.8-2B hybrid-GDN decode
groups, reproduced on Honeykrisp, so the defect is in the S32 build,
not a driver). The env arm accepted every device, including G18G.

## Measurement (packaged driver 6f9c4c547a)

Harness `g18g_r2s32_decode_parity.py`: Qwen3-4B-Instruct-2507-4bit,
greedy argmax decode loop, 24 steps after an 11-token prefill,
per-step `max |logits_a - logits_b|` in fp32. Three legs in one process,
each a fresh prompt cache:

- leg A: defaults
- leg B: `MLX_OMARCHY_MULTI_R2S16=1` + `MLX_OMARCHY_MULTI_R2S32=1`
  (dispatches `QmmVecQ4MultiSubgroupBF16R2S32W2UpfrontFast`, kernel
  enum 1409 of build `13c8597e5`, for the fused decode Multi pick)
- leg C: `MLX_OMARCHY_MULTI_R2S16=1` alone (dispatches the
  R2S16W2UpfrontFast kernels 812/813)

Result: `ac_max = 0.0` at every step (R2S16 is bit-identical to
default), `ab_max` is non-zero from step 1 and grows: 12.77, 12.06,
16.30, 19.21, 24.73, 20.28, 15.59, 17.50, 23.59, 16.80, 24.00, 16.62,
18.53, 25.55, 20.19, 23.89, 22.14, 26.55, 25.06, **35.30**, 23.31,
25.58, 16.97. First greedy-token divergence at step 1
(`toks_a=[279,1616,821,...]` vs `toks_b=[279,5068,67910,...]`).

E2E cross-check in `logs/w95-multi-sweep.json`: the same env arm is the
only one of six to produce a different `ids_sha16`
(`34aedd172323fb40` vs `fb4655112e59e156` on all other arms) while
being +3.12% tok/s — the faster number is for wrong tokens.

## Guard landed

`qmm_multi_r2s32_default_part` now refuses `device_name` containing
`G18G` before the env read, so no override or future admission path can
arm kernel 1409 on G18G. Unit test
`TEST_CASE("qmm multi R2S32W2UpfrontFast stays blocked on G18G under every arm")`
in `overlay/tests/omarchy/test_matmul_family.cpp` asserts the refusal
under env unset, `=1`, and `=0`, and that the env arm still functions
for non-G18G names (bisect reachability preserved).

## Doctest verification

Test binary = `.work` lib objects @ `13c8597e5` + test TU and device.h
@ `57bef28f4` (the gate is a pure inline in device.h, compiled into the
test TU), run on the M6 Mini:

```
[doctest] test cases: 1 | 1 passed | 0 failed | 123 skipped
[doctest] assertions: 7 | 7 passed | 0 failed |
[doctest] Status: SUCCESS!
```
