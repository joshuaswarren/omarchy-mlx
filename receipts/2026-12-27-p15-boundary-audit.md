# P15: boundary-receipt audit — trig invariance + L2 sector policy

**Claim row:** P15. **Verdict: two no-op proofs.** Both open items audit out as
already-correct: RoPE is bit-near-identical to Metal, and the raw `sin`/`cos`
divergence is the documented `omarchy_trig` contract — which is load-bearing for
the RoPE parity itself. The one enabled-but-unused Vulkan extension is a stub on
the runtime jw16 boots, so chaining it would be dead code.

Repro: `tests/trig_backend_parity.py` (this commit) — deterministic LCG inputs,
dumps f32 bit patterns, `compare` reports bit-exact count / max ULP / max abs /
f64 oracle error.

## Legs

- **Vulkan:** jw16 — Apple M1 Max (G13C C0), `aurora` DRM driver
  (`/sys/class/drm/renderD128 → bus/platform/drivers/aurora`), Mesa/Borealis
  26.3.0-devel, mlx-omarchy `0.33.0.dev202612222254+9cb5c63ea`, wb299 venv.
- **Metal reference:** macstudio — M1 Ultra, upstream MLX 0.29.3.

## Trig-invariance

| case | bitexact/n | max abs A-vs-B | err A vs f64 | err B vs f64 |
|---|---|---|---|---|
| `fast.rope` trad=False, base 1e4 | 6528/8192 | 1.19e-7 | 1.1e-5 | 1.1e-5 |
| `fast.rope` trad=False, off 512 | 6181/8192 | 1.19e-7 | 1.0e-4 | 1.0e-4 |
| `fast.rope` trad=False, base 5e5 off 2048 | 6324/8192 | 1.19e-7 | 3.4e-4 | 3.4e-4 |
| `fast.rope` traditional, base 1e4 | 6516/8192 | 1.19e-7 | 0 | 0 |
| `mx.sin` builtin band (\|x\|≤1e4) | 40/700 | 6.85e-4 | 6.85e-4 | 9.3e-8 |
| `mx.cos` builtin band | 37/700 | 6.34e-4 | 6.34e-4 | 6.7e-8 |
| `mx.sin` reduced band (1e4–5e5) | 88/700 | 5.5e-7 | 5.6e-7 | 8.2e-8 |
| `mx.cos` reduced band | 77/700 | 7.3e-7 | 7.2e-7 | 8.8e-8 |
| edges \|x\|>5e5 | — | NaN-vs-finite ×6 | NaN (contract) | finite |

Offset probe (T=64, D=128, f32, offsets 0/2048/8000/9500): max abs diff
**6.0e-8** at every offset — long context holds.

### Findings

1. **RoPE parity holds, including at long context.** `mx.fast.rope` on Borealis
   matches upstream Metal within ~1 ULP at every tested offset — including 9500,
   where the builtin sin errors peak. Decomposed implied trig: the two legs
   agree to 1.2e-7 while *both* err ~7.5e-4 vs f64 at angle ~9500 — upstream
   Metal's fused rope is equally approximate there, and the error curves match.
2. **Raw `sin`/`cos` diverges in the builtin band — documented contract.**
   Borealis's GLSL builtin degrades ~linearly with |x| (≈6e-5 at 1k → ≈7e-4 at
   1e4) where Metal's sits at ~3e-8. `omarchy_trig.h:7-13` documents exactly
   this ("built-ins lose upstream-grade accuracy above ~1e3"); the Cody-Waite
   reduced band is *tighter* (≤7.3e-7) than the raw builtin it bypasses.
3. **Fixing the builtin band would be a regression, not a fix.** Routing args
   <1e4 through `omarchy_trig_reduce` would make elementwise `sin`/`cos` more
   accurate (~7e-7 uniform) — but `fast_rope.comp` shares the header, so the
   fused rope would then diverge from upstream Metal's equally-approximate rope
   trig by exactly the ~7e-4 we measured. The current contract preserves both
   fused==composed bit-identity and cross-backend RoPE parity.
4. `|x|>5e5` NaN refusal is the documented contract (`OMARCHY_TRIG_LIMIT`);
   Metal returns finite garbage there instead — bounded, deliberate.

## L2 sector / cache-policy audit

Expressible policy surface on jw16's `aurora` runtime vs omarchy's actual use:

| lever | where | status |
|---|---|---|
| `AGX_BO_GPU_CACHED` (GPU L2+SLC write-back PTEs, `DRM_AURORA_VM_PROT_CACHED`) | driver grants automatically to pure DEVICE_LOCAL non-HOST_VISIBLE private allocs — `hk_device_memory.c:789-795` | **Used.** `malloc_weight`/`weight_memory_type_for_size` (`allocator.cpp:190-196`) targets that exact type (heap[0] 23.66 GiB); staging takes HOST_VISIBLE|COHERENT (necessarily uncached) |
| `VK_EXT_memory_priority` / `pageable_device_local_memory` | enabled `device.cpp:1794-1801`; never chained into any `VkMemoryAllocateInfo` (`allocator.cpp:204,373,988` bare) | **Correctly unused.** priority≥1.0 → `agx_bo_set_resident` → `agx_aurora_v2_bo_set_resident` is a stub returning 0 — "drm/aurora has no shrinker: every BO stays resident" (`agx_device_aurora.c:624-633`). The ext is exposed only because `DRM_ASAHI_FEATURE_GEM_RESIDENCY` is set with "everything stays resident" (`agx_device_aurora.c:252`). The real `GEM_RESIDENCY` ioctl exists only on the legacy `drm/asahi` runtime jw16 does not boot. Chaining it would be dead code on the target |
| `vkSetDeviceMemoryPriorityEXT` | `hk_device_memory.c` same `hk_set_memory_priority` path | same stub — no-op |
| shader `coherent`/`restrict` quals + encoder flush/invalidate | `shaders/*.comp`, `encoder.cpp` Flush/InvalidateNoncoherent | used where buffers are non-coherent host-visible |
| per-access L2 sector hints | not expressible: no SPIR-V/Vulkan path into AGX ISA sector policy; compiler tree carries no such knob | n/a |

**Conclusion:** every residency/cache lever the platform actually exposes is
already exercised through memory-type selection; the single enabled-but-unused
extension is a semantic no-op on the aurora-v2 driver. No gap, no patch.

## Residuals / bounds

- Raw `mx.sin`/`mx.cos` in the \|x\|∈[1e3,1e4] band err ≤ ~7e-4 vs Metal — real,
  bounded, documented. Any consumer wanting Metal-parity elementwise trig below
  1e4 has no lever today; making one is a contract change (item 3 above), not a
  bug fix.
- `AGX_BO_GPU_CACHED` on jw16 is inferred from the memory-type route
  (`test-hk-memory-types.c` exists but was not executed on the host).
- Probe covers f32 only; bf16/f16 rope legs share the same `omarchy_trig_*`
  wrappers and `rope_round` storage rounding (`fast_rope.comp:95-163`).
