# P15 boundary-receipt audit: trig invariance + L2 sector policy

Date: 2026-12-25. Audit target: M1 Max (G13C, Borealis Vulkan) vs the
pinned macOS MLX build. Audit performed on the dev box (no GPU); the
staged probe `omarchy_boundary_audit_tests` is the hardware leg.

Verdict on both items: **no-op proof** — neither is a code defect. The
trig differences are structural (same hardware unit, bounded documented
envelope) and the L2 policy is kernel/firmware-bound with a designed
fallback. One probe commit is staged so the M1 Max run can attach
measured numbers to each claim.

## Item 1 — trig invariance (`sin`/`cos`/RoPE, Vulkan vs Metal)

### What the driver actually lowers

On G13C (`agx_preprocess_nir_internal`, mesa-1
`src/asahi/compiler/agx_compile.c:19983-85`) the chip classifies as AGX2:
`g17p`, `g18g` and `m5` are all false, so `native=0`. The exact
Cody-Waite (`reduce_cody_waite`, PIO2_1/2/3) and Payne-Hanek
(`reduce_payne_hanek`, 128-bit 2/pi window for |x| >= 2^22) lowering is
gated on `wants_exact_fp32()` = `s->info.internal`
(`agx_nir_lower_math.c:69-72`) — **internal Mesa shaders only**.
Application compute shaders take the stock path
(`agx_compile.c:11772+`): turns via `x * M_1_PI/2` -> `ffract` ->
`nir_fsin_agx` -> hardware `sin_pt_1`/`sin_pt_2`, documented "a few ulp
off" (~line 435). The Apple-parity `fsinc_agx3` three-piece lowering
(constants 0x3f22f983/0x32dc9c88/0x25a94fe1, magic 0x4b400000) is
G17P+/AGX3-only — unreachable on G13C.

The Metal side (pinned MLX): `rope.metal` uses `metal::fast::sin/cos`
with `exp2(-d*base)` inv_freq; elementwise `unary_ops.h` uses
`metal::precise::sin/cos`. `fast::` is Apple's reduced-accuracy SFU path
and itself collapses above ~1e4 radians.

### Why this is structural, not a defect

1. Both drivers reach the same `sin_pt` hardware unit on G13C. The
   residual difference is each compiler's constant folding around it —
   a few-ulp envelope, not a divergence axis.
2. omarchy-mlx does not rely on the raw built-in above its proven
   envelope: every unbounded-arg trig path goes through
   `overlay/mlx/backend/omarchy/shaders/omarchy_trig.h` (contract
   commit `79a53e388`): Cody-Waite with C1 = 6.28125 (exact for
   |k| <= 83468), raw built-in only for |x| <= 1e4, shared reduction
   for 1e4 < |x| <= 5e5, NaN above. Wiring audit: only the FFT
   twiddles (`fft_c2c.comp`, `fft_stage.comp`) call raw `sin`/`cos`,
   bounded by construction — documented in
   `receipts/2026-10-03-trig-contract/README.md`.
3. RoPE is additionally guarded on the host: `RoPE::eval_gpu` refuses
   `theta_max > 5e5` by name (primitives.cpp:35379) rather than
   dispatching above the envelope; omarchy mirrors Metal's
   `exp(-i*beta)` inv_freq structure, and `rope_round()` in the fused
   kernels rounds intermediates to storage precision (fp16/bf16),
   absorbing sub-grid ulp deltas.
4. The parity oracle is float64, not a macOS fixture: Metal `fast::`
   is *less* accurate than truth in the reduction band, so a pinned
   macOS fixture above 1e4 would embed the reference's own error. Any
   residual vs-Metal delta in the 1e4..5e5 band is omarchy being more
   accurate — not a defect to fix.
5. Prior same-backend receipt `receipts/2026-11-27-g13c-sdpa-partrig.md`
   verified 0-ULP on this exact chip for the fused RoPE path.

**No repro exists.** `omarchy_boundary_audit_tests` re-measures the
bands on hardware: `trig |x|<=1e4` and `1e4<|x|<=5e5` sweeps at the W8
contract pins plus odd-pi/2-multiple stress args, NaN leg above 5e5,
`fast::rope` vs float64 at offsets 0 (built-in band) and 20000
(reduction band) with the derived `theta * 2^-23 + 1e-6` per-element
bound, and the host-side refusal at offset 600000.

## Item 2 — L2 sector policy (AGX sector/cache hints)

### What the mechanism actually is

The `cache`/`discard` hints in `agx3_*_core.h` are register-source SSA
lifetime hints, not memory/L2 policy. The only L2-relevant policy is
`DRM_ASAHI_BIND_CACHED` / `AGX_BO_CACHED = 1<<12` — PTE-leaf
cacheability set at `agx_bo_bind` time. Driver-side it is strictly
opt-in: `hk_cached_binds_supported` probes the kernel
(`3fd185a69b11` skips the probe where the flag is ignored,
`fadf4c6853b9` silences the designed EINVAL, `7cdb02a6f8b8` requires
exact opt-in), and `da1841890d00`/`95f598e8a90e` (carry of
aurora-silicon/mesa#1631) advertise a pure `DEVICE_LOCAL` GPU-cached
memory type for weights when supported.

### Why this is firmware-bound, not a defect

1. Support is decided by the kernel+firmware pair, not by anything in
   omarchy-mlx or this driver code. Receipt evidence shows even M6's
   kernel predates `75ba30cbbf58` ("add opt-in DRM_ASAHI_BIND_CACHED",
   Dec 7) — per-process EINVAL then designed uncached fallback. G13C's
   kernel is older still and will not qualify.
2. omarchy-mlx's selector machinery already routes it correctly when
   advertised: `local_device_memory_type` (pure `DEVICE_LOCAL` &
   `!HOST_VISIBLE` on a device-local heap, largest wins),
   `mapped_device_local_memory_type`, `staging_memory_type`,
   `weight_memory_type`/`weight_memory_type_for_size` (budget-aware,
   64 MiB `kWeightHeapHeadroomBytes`), `vram_activation_memory_type`
   (opt-in gated). When no pure-local type is advertised every selector
   refuses closed to `UINT32_MAX` — the designed uncached fallback —
   while mapped UMA weights still land on the unified device-local
   type.
3. The synthetic legs of the probe pin all three contracts: uncached
   UMA layout refuses closed, cached-advertising layout routes type 2,
   missing staging heap refuses closed.

**No repro exists.** The live leg is a census: the probe enumerates the
device's `VkPhysicalDeviceMemoryProperties` and prints the type table —
whether a pure-local type is advertised is the empirical proof of which
regime jw16 is in. If the M5/M1 kernels later qualify cached binds, the
same probe shows `weight_route=<idx>` instead of `none`.

## Staged hardware leg

`overlay/tests/omarchy/test_boundary_audit.cpp`, target
`omarchy_boundary_audit_tests` (doctest; selector legs are host-only,
device legs self-skip without a qualifying Vulkan device). Run on the
M1 Max under `/tmp/m1-gpu.lock`:

```
ctest -R omarchy_boundary_audit_tests --output-on-failure
```

Paste stdout (the `census:`/`trig`/`rope` lines) into the follow-on
receipt; the CHECKs pin the contracts, the printed numbers are the
measured evidence.

## What was not audited

- jwm1 (13-inch M1) — same G13 family, same conclusion expected.
- A pinned macOS MLX fixture for the boundary — deliberately rejected
  as an oracle (embeds Metal `fast::` error; see item 1 point 4).
- Sector/prefetch tuning upside *if* cached binds ever qualify — no
  device in the fleet can measure that today.
