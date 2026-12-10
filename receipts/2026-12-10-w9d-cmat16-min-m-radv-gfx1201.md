# RADV GFX1201: CMAT16 f16x prefill floor + arm order

Part: `AMD Radeon RX 9070 (RADV GFX1201)` (Mesa RADV 26.3.1-arch1.3, RDNA4,
eGPU on aarch64 Thunderbolt, kernel `7.3.0-6-1-egpu-ARCH`, amdgpu at PCI
`0001:05:00.0`, Vulkan `apiVersion 1.4.363`, `subgroupSize=64`,
`min/maxSubgroupSize=32/64`, `shaderBFloat16CooperativeMatrix=true`, 20
coopmat shapes including both `M16xN16xK16 f16->f32` and `bf16->f32`
subgroup shapes).
Model: `mlx-community/Qwen3-4B-4bit` (36 layers, hd=128, GQA, no outgate);
snapshot `4dcb3d101c2a062e5c1d4bb173588c54ea6c4d25`, `model.safetensors`
sha256 `e240c0bdc0ebb0681bf0da0f98d9719fd6ebe269a3633f81542c13e81345651d`.
Producing lib: `libmlx.so` sha256 `a47d88e259c8…` built from `d920c62b8` +
`MLX_OMARCHY_GPU_PROFILING=ON` (per-dispatch VkQueryPool timestamps); the
patched build carries only this header + dispatch change on top.
Thermal: amdgpu edge/junction ~45 C at probe (crit 110 C); no limiting.
Vulkan device reopen: clean (post-bench re-open + two evals, no wedge).

## Change

1. `qmm_prefill_select.h`: `qmm_cmat16_min_m_default(device_name)` —
   `GFX120*` -> 64, all other devices keep the RX-7600-measured 1024;
   `qmm_cmat16_min_m_requested` keeps the
   `MLX_OMARCHY_QMM_CMAT16_MIN_M` env override.
2. `primitives.cpp`: the fp16-operand CMAT16 arm
   (`QmmPrefillCoopmat16BF16M*`, pinned sg32 tile) is evaluated BEFORE
   the wave64 bf16-operand arm (`QmmPrefillCoopmatBF16x16`) inside the
   BF16-direct coopmat16 block, plus the floor hook swap at
   `kQmmCmat16F16xMinM`.
3. `test_capability_simulation.cpp`: dispatch mirror updated to the new
   arm order, `cmat16_subgroup_ok` (native-32 || native-64 || pin32
   admitted >=128 wg) replaces the bare `subgroup_size==32`, the
   `matrix_m >= cmat16_min_m` clause and the bf16 arm's
   `%16`/`%64` alignment clauses are modeled, and the pin32 hw-backing
   check matches `require_backed`.

## Why

The 1024 floor was measured on RX 7600 (RDNA3): wash near m~530, 2.17x at
~2060 (`receipts/2026-12-06-radv-coopmat-gate-map`). On GFX1201 the f16x
arm leads FMA at every probed m, and leads the wave64 bf16 arm ~2x at
near-equal m, so it should both fire earlier and preempt on the aligned
shapes it previously lost.

## Measured (GPU kernel time, n=494 dispatches each, VkQueryPool)

matrix_m = prompt rows after template shift (prompt N -> m = N-1 here).

| m | arm fired | kernel ms | FMA ms | speedup |
|---|---|---|---|---|
| 32 | BF16x16 | 68.0 | 151.3 (Rows8) | 2.2x |
| 64 | BF16x16 | 103.3 | 239.7 | 2.3x |
| 127 | f16x M128K32N64 | 125.0 | 354.0 | 2.8x |
| 191 | f16x M128K32N64 | 186.6 | 408.0 | 2.2x |
| 255 | f16x M128K32N64 | 187.6 | 475.0 | 2.5x |
| 383 | f16x M128K32N64 | 238.0 | 682.6 | 2.9x |
| 511 | f16x M128K32N64 | 295.1 | 717.0 | 2.4x |
| 128 | BF16x16 | 235.7 | 368.6 | 1.6x |
| 256 | BF16x16 | 363.2 | 469.9 | 1.3x |
| 384 | BF16x16 | 503.9 | 726.6 | 1.4x |

f16x vs BF16x16 at near-equal m: 125.0 vs 235.7 (m~128), 187.6 vs 363.2
(m~256), 238.0 vs 503.9 (m~384) — the f16x tile is ~1.9-2.1x faster on
this part, so evaluating it first also fixes the aligned-m regression
where the old order preferred the slower wave64 arm. On RADV both
shapes are advertised, so the wave64 arm is now shadowed on this part;
it stays for devices advertising only the bf16 16x16x16 shape.

Default-off-to-on verification of the floor: `CMAT16_MIN_M=999999` at
ctx2048 restores `QmmPrefillFmaPreciseBF16` (3.37s) — the env floor is
the only lever between FMA and the coopmat16 arms.

## Matched ABBA (unprofiled wall, same lib, env-forced)

Qwen3-4B-4bit, `--tokens 64 --prompt-tokens 512` (m=511, unaligned — the
regime the floor opens), decode already on the fused online-rope SDPA:

| arm | tok/s | ms/tok med | toksha |
|---|---|---|---|
| default (FMA) | 51.26 | 10.61 | e8340de374a11908 |
| MIN_M=64 (f16x) | 57.13 | 12.02 | e8340de374a11908 |
| MIN_M=64 (f16x) | 55.92 | 12.41 | e8340de374a11908 |
| default (FMA) | 45.28 | 12.68 | e8340de374a11908 |

+~12-25% total throughput on the f16x arm. Generated ids were identical
in this matched run; the arm's contract stays "not bit-equal by
construction" (bf16 x stages as fp16, fp16 dequantized B).

## Default-on verification (patched lib)

`libmlx.so` sha256 `85f9f60b1e91bf16d79bd8dee89f03d89afa7319d80c2d09c11ba3e67aab5dd9`
(0.32.4 + this change, `MLX_OMARCHY_GPU_PROFILING=ON`), installed into
the bench venv, no route-forcing env:

- prompt 129 (m=128, %16-aligned): `QmmPrefillCoopmat16BF16M128K32N64`
  n=494 — the f16x arm now preempts the wave64 bf16 arm on the aligned
  shape it previously lost (arm-order change verified).
- prompt 128 (m=127, unaligned): same kernel n=494 — fires under the
  new GFX120x=64 floor where the RX-7600-measured 1024 floor refused
  (floor change verified).

Matched unprofiled ABBA, `--tokens 64 --prompt-tokens 512` (m=511):

| arm | tok/s | ms/tok med | toksha |
|---|---|---|---|
| default-on (f16x) | 70.75 | 9.23 | 5341e6b2646979a7 |
| default-on (f16x) | 70.24 | 9.24 | 5341e6b2646979a7 |
| MIN_M=999999 (old route) | 54.04 | 9.59 | 5341e6b2646979a7 |

+30.9% total throughput with the floor+reorder on, generated ids
identical (the f16x arm is bit-equal to the refused-route output on
this shape in this run).

## Capabilities evidence

`shaderBFloat16CooperativeMatrix` advertises the exact M16xN16xK16
bf16->f32 subgroup shape on this driver; `subgroupSize=64` native with
`requiredSubgroupSize=32` pinning legal (the f16x tile builds pin sg32).

## Commands

```
VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/radeon_icd.json \
  MLX_OMARCHY_GPU_PROFILE=<path>.ndjson \
  [MLX_OMARCHY_QMM_CMAT16_MIN_M=64] \
  ~/.venvs/w9D-matrix/bin/python ~/scratch/g13c-bench.py \
  --model mlx-community/Qwen3-4B-4bit --tokens 64 --prompt-tokens <N>
# sweep prompts used: 33/65/128/129/192/256/257/384/385/512/2048
# analyzer: ~/scratch/radv-prof/prof_top.py <file>.ndjson
```

## Provenance (`scripts/mlx_provenance.py`)

Verified 2026-12-10 against the bench venv's installed copy of the
profiling lib cited above (`libmlx.so` sha256 `a47d88e259c8…`):

```json
{
  "dist": "mlx-omarchy",
  "verified": "match",
  "mismatch": null,
  "files": [
    {
      "path": "mlx/core.cpython-314-aarch64-linux-gnu.so",
      "label": "mlx.core extension",
      "sha256": "394de24066e5d6d7bea6471f9cf1889f86482aa2262f843b60368ce54b4860b4",
      "record_sha256": "394de24066e5d6d7bea6471f9cf1889f86482aa2262f843b60368ce54b4860b4",
      "match": true
    },
    {
      "path": "mlx/lib/libmlx.so",
      "label": "mlx/lib/libmlx.so",
      "sha256": "a47d88e259c84b4c7401b05ac8ad51ee5119bb17bc20298302a8d8c2db5c8757",
      "record_sha256": "a47d88e259c84b4c7401b05ac8ad51ee5119bb17bc20298302a8d8c2db5c8757",
      "match": true
    }
  ],
  "dist_version": "0.32.4",
  "mx_version": "0.32.4",
  "version_match": true
}
```

The default-on bench lib `85f9f60b` was superseded in place by the
stacked follow-up libs; the merged descendant `91712d9e` verifies
`match` under the same script (see the resnorm receipt).
