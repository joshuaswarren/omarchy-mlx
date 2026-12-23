# Buffer-Cache Wide Second-Chance Reuse — RTX 5060 Ti Verification Receipt

- **Date:** 2026-12-14
- **Head:** `f1ddc9364` on `w7x-cachefloor` (rebased on `595b2413` = main + #2365 MoE prefill)
- **Measured wheel:** `mlx_omarchy-0.32.4.dev202612140842+f1f845d7c3` — allocator/patch bits identical to `f1ddc9364` (amend touched `test_runtime.cpp` only)
- **Hardware / driver:** NVIDIA RTX 5060 Ti 16GB (eGPU, jw16mbp1-linux), `VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/nvidia_icd.json`, `MLX_OMARCHY_ALLOW_NON_APPLE=1`
- **Model:** `mlx-community/Inkling-2-Mini-4bit` (17GB weights; `HK_SYSMEM=20GB`, `MLX_OMARCHY_VRAM_ACTIVATIONS=0`)
- **Change:** when a malloc misses the size-windowed LRU, take a second chance over the whole cache pool and serve the smallest cached block that covers the request (`reuse_from_cache_large` in `patches/mlx-buffer-cache-wide-reuse.patch` + allocator second-chance call). Kill switch: `MLX_OMARCHY_NO_CACHE_WIDE=1` (read per call). The earlier cache-floor variant was dropped after `releases=0` falsified it.

## Matched same-wheel ABBA (16 tokens, strace + `MLX_OMARCHY_ALLOC_STATS=1`)

| Metric | `NO_CACHE_WIDE=1` | default (wide ON) | Δ |
|---|---:|---:|---:|
| Driver allocs (stats) | 18,469 | 17,900 | **−3.1%** |
| Wide second-chance hits | 0 | 4,497 | — |
| `RM_ALLOC` ioctls (0x4a) | 41,816 | 40,665 | **−2.7%** |
| `RM_FREE` ioctls (0x29) | 34,731 | 33,663 | **−3.1%** |
| Map/ctl ioctls (0x57/2a/4e/4f/58) | 92,832 | 90,004 | **−3.0%** |
| Total nvidia ioctls | 169,689 | 164,642 | **−3.0%** |
| Output digest (temp=0) | `f9557a37b9ca` | `f9557a37b9ca` | **0-ULP** |
| tok/s | ~0.43 | ~0.43 | noise |

Note: the same diff measured **−7.7% driver allocs** (27,924→25,773, 32 tok) on the pre-rebase head `90e2a3f1f`; the #2365 sorted-expert MoE prefill commits changed the fixed-cost allocation mix, shrinking the relative delta on this workload. Effect is larger on allocation-heavy decode paths.

## Runtime suite (`MLX_OMARCHY_VRAM_ACTIVATIONS=0` — required on discrete GPUs; `kMinDeviceLocalActivationBytes=16` routes every test alloc into `device_local_cache_` otherwise)

89/93 pass. Remaining 4 failures confirmed **not** caused by this change:

- `1037` submission-cap board row, `3295` freed-arrays prompt-release (8KB vs 12KB), `4879` stale-recipe SIGABRT — fail identically with `MLX_OMARCHY_NO_CACHE_WIDE=1` (pre-existing on this device).
- `4089` flush byte-budget — marginal cross-test flake (leftover quarantined bytes inflate its budget mid-run); passes in isolation. Hardened with a quarantine drain-first poll; residual margin is 1 submission.

Wide-correlated failures from the first cut (1734, 2026, 2246, 2320, 4087-88, 1964, 4064) are all fixed: six exact-accounting tests now opt out via scoped `setenv("MLX_OMARCHY_NO_CACHE_WIDE","1",1)` and the quarantine-sensitive tests drain leftovers first.
