# RADV GFX1201 ResNorm D=2560 — VecFast admission

2026-12-10, lane w9D. Admit `RADV GFX1201` into `resnorm_vec_default_part` so the
fused-ResNorm epilogue at D=2560 (Qwen3-4B hidden) runs
`QmmVecQ4ResNormBF16R2S8W2VecFast` (0-ULP trimmed tile) instead of plain
`QmmVecQ4ResNormBF16R2S8W2`. The Vec→VecFast upgrade already fires through
`qmm_fast_only_default_part` (admitted in the earlier sg32-pin work); only the
outer `resnorm_vec` gate was missing RADV.

## Environment

- Host: RX 9070 eGPU bench host (aarch64 Omarchy), kernel `7.3.0-6-1-egpu-ARCH`
- Device: `AMD Radeon RX 9070 (RADV GFX1201)`, Mesa `26.3.1-arch1.3`, Vulkan 1.4.363
- Model: `mlx-community/Qwen3-4B-4bit` (hidden 2560 → ResNorm D=2560)
- Bench: `VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/radeon_icd.json python3 ~/scratch/g13c-bench.py --model mlx-community/Qwen3-4B-4bit --tokens 64 --prompt-tokens 512`
- Producing lib: `libmlx.so` sha256 `91712d9e00d98904…` (0.32.4 + #2105 stack + this hook), GPU_PROFILING=ON
- Each rep is a fresh process (device reopen per arm verified by construction)

## Variant sweep (one process each, GPU kernel totals from `MLX_OMARCHY_GPU_PROFILE`)

| arm | ResNorm kernel dispatched | tot_ms | med_us | toksha |
|---|---|---|---|---|
| base | `QmmVecQ4ResNormBF16R2S8W2` | 372.6 | 49.6 | `5341e6b2646979a7` |
| `MLX_OMARCHY_RESNORM_VEC=1` | `QmmVecQ4ResNormBF16R2S8W2VecFast` | **291.1** | **41.2** | `5341e6b2646979a7` |
| `VEC=1` + `MLX_OMARCHY_RESNORM_D2560_R2S10=1` | `QmmVecQ4ResNormBF16R2S10W2VecFast` | 305.5 | 42.1 | `5341e6b2646979a7` |
| `MLX_OMARCHY_RESNORM_VEC4=1` | `QmmVecQ4ResNormVec4BF16R2S16W2` | 433.3 | 57.5 | `5341e6b2646979a7` |
| `VEC4=1` + `MLX_OMARCHY_RESNORM_R2S32=1` | `QmmVecQ4ResNormVec4BF16R2S32W2` | 353.4 | 51.3 | `5341e6b2646979a7` |

Verdict: `R2S8W2VecFast` −21.9% kernel total / −17% median. The Vec4 tiles lose
at this width — plain R2S16W2 +16% kernel (matches the −4% e2e already recorded
for that tile on this part), plain R2S32W2 only −5% (40 WGs single wave, but the
uvec4 tile's longer prologue eats the wave win at this occupancy).

## Matched ABBA, default-on lib (arms: unset vs `MLX_OMARCHY_RESNORM_VEC=0`)

ms/tok medians, alternating reps:

| rep | default (VecFast) | vec0 (R2S8W2) |
|---|---|---|
| 1 | 13.60 | 14.37 |
| 2 | 16.33 | 14.31 |
| 3 | 13.52 | 18.03 |

Median-of-medians: 13.60 vs 14.37 ms/tok = **−5.4% decode step**, 2/3 pairs in
favor (eGPU host shows ±15% session drift under sustained load; kernel-level
−21.9% on a 23.5%-share kernel is the cleaner signal). Greedy toksha identical
on every arm: `5341e6b2646979a7`.

Dispatch trace on patched lib, no env vars: profile `vecdefault.ndjson` shows
`QmmVecQ4ResNormBF16R2S8W2VecFast` n=6454 — default-on confirmed.

## Kill switch

`MLX_OMARCHY_RESNORM_VEC=0` restores plain `QmmVecQ4ResNormBF16R2S8W2`
(env-first override already exists in `resnorm_vec_default_part`).

## Scope

`resnorm_vec` only fires at `shape[0] ∈ {2048, 2560, 4096}` with
`matrix_k % 512 == 0` and plane-aligned offsets; at 4096 the pre-existing
RADV Vec4/R2S32/FastD4096 route still wins (vec4 gate runs first), so the new
admission changes D=2560 and D=2048 rows only. capsim:
`test_capability_simulation.cpp` pins `resnorm_vec_default_part(rx9070)` true
and `rx9070_no_drv` false.

## Provenance (`scripts/mlx_provenance.py`)

Verified 2026-12-10 against the bench venv's installed copy of the
producing lib above (`libmlx.so` sha256 `91712d9e00d9…`):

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
      "sha256": "91712d9e00d989045d1c1f6bbe20ea86900c0967378def5a54f66479b7aa3cbd",
      "record_sha256": "91712d9e00d989045d1c1f6bbe20ea86900c0967378def5a54f66479b7aa3cbd",
      "match": true
    }
  ],
  "dist_version": "0.32.4",
  "mx_version": "0.32.4",
  "version_match": true
}
```
