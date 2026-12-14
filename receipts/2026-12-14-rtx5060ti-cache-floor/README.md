# RTX 5060 Ti: reuse-cache floor for the malloc pressure path

Date: 2026-12-14. Lane: w7B. Part: NVIDIA GeForce RTX 5060 Ti
(proprietary 620.73.04, eGPU over Thunderbolt on M1 Max host).
Wheel: mlx_omarchy-0.32.4.dev202612140930+cb664c6.

## The fix (code-verified)

`VulkanAllocator::malloc` runs `cache.release_cached_buffers(held -
ceiling)` on every malloc while `held > ceiling` — and the release clears
the whole pool at >= 0.9·pool. On the 17 GB Inkling-2 case (weights keep
held over the driver-learned `admission_ceiling_` permanently) that is a
full cache wipe per temporary (w7X measured 37.8K NV_ESC_RM_ALLOC +
30.7K NV_ESC_RM_FREE on that path, ~0.43 tok/s).

`cache_release_target(over, pool, floor)` caps the release at
`pool - floor` (`MLX_OMARCHY_CACHE_FLOOR_MB`, 512 MiB default, 0 = the
exact old behavior). The OOM retry below still `clear()`s fully when the
driver actually refuses — the floor only bounds the eager path.

Tests: 7 cases in test_vram_activations.cpp (floor cap, at/below-floor
zero-release, no-pressure zero, floor-0 legacy) — all pass.

## Bench attempts on jw16 (all under strace, pinned nvidia_icd.json)

1. Inkling-2-Mini-4bit decode legs: model loads ~15.9 GB resident but a
   co-tenant darkhorse splice llama-server (:8080, ~1.2 GB) leaves no
   activation headroom; legs OOM'd (NVRM asserts) and one leg hit
   VK_ERROR_DEVICE_LOST (recovered, no Xid, no host damage). The eGPU
   over Thunderbolt drops the link under sustained OOM churn — the exact
   failure discrete_working_set_blocks exists to prevent.
2. Ballast microbench: `pressure.py` can only reach ~16 GB device-local
   active before the driver refuses at its per-process client limit
   (warning: heap reports 50150019072 B, client limit 33433346048 B) —
   held never crosses the 46.7 GB-reported heap ceiling, arms identical
   (nvioctls 4491 both, ~500 allocs/s).
3. Learned-ceiling variant (forced 20 GB refusal, resident 4 GB,
   300x64 MB temps): identical arms again — freed temporaries do not
   populate the reuse pool in this loop shape, so there is no cache to
   drain. receipts in ~/scratch/w7B-rtxfloor/out/ (strace-*.log,
   out-*.log, summary.txt).

## Honest status

The storm's e2e delta needs a real driver-refusal `admission_ceiling_`,
which only the 17 GB model crowding VRAM produces — and that window is
blocked by the splice co-tenant and the eGPU's device-loss behavior. The
PR ships the mechanism fix + tests + kill switch; the speedup claim is
NOT asserted (needs the model window, or a bench that produces cached,
reusable blocks under learned pressure).

Author-Model: devin/swe-2
