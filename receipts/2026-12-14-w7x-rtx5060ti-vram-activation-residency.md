# VRAM activation residency gate — RTX 5060 Ti (Inkling-2-Mini-4bit)

**Lane**: w7X · **Date**: 2026-12-14 · **Branch**: `w7x/vram-activation-residency` @ `f1fc1e929`
**Wheel**: `0.32.4.dev202612140414+diag.f1fc1e9` on jw16mbp1-linux (RTX 5060 Ti 16 GB eGPU, aarch64)

## Change
`should_use_device_local_activation` gains a residency gate on the
env-unset default route: host-route activations when
`weight_memory_ + kDeviceLocalActivationReserveBytes (1 GiB)` exceeds the
device-local heap. Explicit `MLX_OMARCHY_VRAM_ACTIVATIONS=1` stays a
force-on; `=0` stays the kill switch. Working sets that fit VRAM are
byte-identical.

## ABBA on the gate wheel (Inkling-2-Mini-4bit, 24 tok, ctx default)
| arm | tok/s | text digest |
|---|--:|---|
| default (gate fires → host-routed) | **1.367** | `da3bb141eec6fb94` |
| `MLX_OMARCHY_VRAM_ACTIVATIONS=1` (force-on) | 0.327 | `da3bb141eec6fb94` |

**+4.2x vs the forced-on arm on the same wheel**; +80% vs the pre-gate
healthy-driver default (0.758 t/s). Identical output text both arms.

## Threshold iteration (why 1 GiB reserve)
First build (`weights > heap`) missed: Inkling-2's ~17 GB weights sit
under the 16 GiB heap on paper, so the strict threshold never fired
(measured 0.334 t/s default vs 1.397 env opt-out). +1 GiB reserve covers
weights that merely crowd the heap.

## Non-regression
- Qwen3-4B (2.3 GB resident ≪ 16 GiB heap): 116.5 t/s — in its normal
  ~114 t/s band; gate does not fire, routing unchanged.
- `omarchy_vram_activations_tests`: all assertions pass incl. 6 new
  residency-gate cases (reserve boundary pinned at ±512 MiB).

## Prior context corrected
- Earlier `vkAllocateMemory` OOMs were a wedged nvidia driver window
  (NVRM iovaspace errors; w92's B60 legs failed concurrently), not a heap
  defect: default env now loads/decodes fine; `HK_SYSMEM` 2/20/31 GB all
  equivalent. `cap_hk_sysmem_to_kernel_limit` already on main is correct.
- Healthy-driver baseline decode was 0.758 t/s, not the 0.231 measured
  inside the wedge window.
