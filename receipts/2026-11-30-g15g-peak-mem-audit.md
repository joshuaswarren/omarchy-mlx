# G15G peak-memory audit — issue #1385

Audit of the elevated `peak_mem_gb` rows reported in
[joshuaswarren/omarchy-mlx#1385](https://github.com/joshuaswarren/omarchy-mlx/issues/1385)
(M3 Air, `apple,j613`, T8122, G15G C0; 2B: 1.70 vs 1.49 GB published, +14%;
4B: 3.15 vs 2.54 GB, +24%) against the wheel the reporter ran
(`mlx-omarchy 0.32.4.dev202611272152+d75a3d0a`, i.e. source at `d75a3d0a`).
This is a source audit, not a hardware run; no new measurements.

## 1. What `peak_mem_gb` measures, end to end

- `receipts/2026-10-09-linux-vs-macos/score_bench.py:110` —
  `"peak_mem_gb": round(mx.get_peak_memory() / 1e9, 2)`, sampled **once**,
  after model load, both warmup generations, every decode pass, the untimed
  prefill warmup, and all timed prefill reps. Nothing calls
  `reset_peak_memory`, so the number is the whole-run high-water with no
  phase attribution.
- `mx.get_peak_memory()` → `overlay/mlx/backend/omarchy/allocator.cpp:1194`
  → `VulkanAllocator::peak_memory_`.
- `peak_memory_` is the high-water of `active_memory_ + weight_memory_`,
  updated in `malloc` (:680), the cache-reuse path (:818) and
  `malloc_weight` (:847). It never decays.
- `active_memory_` accumulates `buf->size` **after** `round_size()`
  (:659→:679): requests above 1 MiB round to one of 8 sub-bins per octave
  (up to +12.5% per buffer); below 1 MiB they round to 4 KiB pages.
- `weight_memory_` accumulates `buf->size` from `malloc_weight` (:826),
  which requests `(size + 3) & ~3` — near-exact weight bytes, no bin
  rounding.
- **Not counted**: the 4 MiB `weight_staging_` buffer
  (`upload_weights`, :220), `transfer_staging_` (:302, raw
  `vkAllocateMemory`), and `host_shadow` `calloc` host copies (:1160). The
  counter under-reports the true footprint; it cannot over-report it.
- `buf->size` is the requested (or deterministically rounded) size, set
  before `vkGetBufferMemoryRequirements` runs — the driver cannot inflate
  the number through allocation padding. A measured +14–24% therefore
  means the G15G run issued a genuinely different, larger request stream.

## 2. G15G working-set candidates

### Ruled out as the delta

- **Allocator bin-rounding.** `round_size` is chip-independent code;
  every published row on the same wheel shares it. It is a systematic bias
  on activations (≤ +12.5% each), not a differential.
- **Memory-type routing.** Which `VkMemoryTypeIndex` a buffer lands in
  does not change `buf->size`; it changes real footprint only (and the
  staging paths it can force are uncounted anyway).
- **The 11885 MiB per-client heap.** A smaller `effective_limit` only
  releases cached buffers earlier; a ceiling cannot raise a high-water.
- **Fixed staging buffers.** Constant-size and uncounted; cannot produce
  a model-proportional delta (the observed gap grows 0.21 → 0.61 GB from
  2B to 4B, faster than the model ratio).

### Hypotheses, in order of fit

- **H1 — a load- or prefill-phase transient sets the peak.** The score
  procedure reports whichever phase allocated the most; if G15G's load or
  prefill path holds a transient buffer (weight-layout conversion,
  extra partial intermediates) the reported number is that transient, not
  the decode working set. Fits the model-proportional delta.
- **H2 — a chip-specific kernel path requests larger temporaries.** The
  per-chip SDPA split limits in `device.h` (:1630, :1662, :1700, :1716)
  carry tuned values for G15S but no G15G entries; G15G falls to generic
  defaults with different block/partition shapes. The reporter's driver
  also advertises coopmat f16/bf16/f32 = 1; if the published-row chips
  ran different kernel variants, workspace differs.
- **H3 — baseline skew.** If the published 1.49/2.54 rows came from an
  older wheel (before `weight_memory_` entered the peak, or with the old
  next-pow2 rounding) or from macOS Metal rows (a different allocator
  accounting entirely), the comparison basis is invalid rather than G15G
  being anomalous. The `env.mlx_dist` field in each score receipt
  identifies which.

## 3. The 618 MHz `asahi.t8122_pstate_cap` vs the decode/prefill asymmetry

Verdict: the clock cap is not the explanation for the asymmetry.

- A uniform cap of 618/1338 MHz (~0.46×) slows everything roughly 2.2×;
  it cannot produce prefill **1.48–1.58× faster** than the M2 Air. The
  silicon at 618 MHz still wins compute-bound work, consistent with the
  coopmat matmul paths being active on this driver.
- [omacom/linux-aurora#531](https://github.com/omacom/linux-aurora/issues/531)
  documents the matching mechanism on this exact machine (J613/T8122):
  each render submission carries a fixed cost — the default
  `m3_render_batch_budget_us` of 4000 µs forces cross-batch flushes — and
  in their experiment **"GPU clock makes no difference."**
- Decode issues ~100+ kernel submissions per token (per-layer matmuls,
  attention, norms, sampling); a 512-token prefill issues few large
  dispatches. A fixed per-submission cost lands almost entirely on decode
  ms/token, producing exactly the reported decode-down/prefill-up
  asymmetry. The reporter's own suspicion — a fixed per-submission or
  wait cost — is the evidenced mechanism; the numerical coincidence of
  0.41–0.43 with 618/1338 ≈ 0.46 is not.
- The reporter's boot args (`asahi.m3_unlocked_wait=1
  asahi.m3_timeout_nohang=1`) exist because the t8122 wait path is
  fragile — plausible fixed-cost contributors per submission.

## 4. Experiments for an M3-Air owner

1. **Phase attribution.** Wrap score_bench (or a short driver) with
   `mx.reset_peak_memory()` + `mx.get_peak_memory()` after load, after
   warmup, after decode, and after prefill — name the phase that sets the
   reported peak. Directly tests H1.
2. **Coopmat off.** `MLX_OMARCHY_NO_COOPMAT=1` full rerun — if peak drops
   toward the published rows and prefill slows, H2's coopmat component is
   confirmed. `MLX_OMARCHY_SDPA_F16_NO_COOPMAT=1` isolates the SDPA
   variant.
3. **Submission budget.** `echo 16000 | sudo tee
   /sys/module/aurora/parameters/m3_render_batch_budget_us` (also try 0),
   rerun decode. A jump toward M2-Air parity confirms the linux-aurora#531
   mechanism and falsifies the clock-cap theory for decode.
4. **Cap lift.** Rerun a short decode with the pstate cap lifted if the
   driver exposes a runtime override — quantifies what clock contributes
   on top of the submission cost.
5. **Reconcile counters.** Record `mx.get_active_memory()` at steady
   decode plus `mx.get_cache_memory()`; compare against any
   `/sys`-visible agx memory stats — separates measured-peak inflation
   from real footprint growth.
6. **Baseline check.** Confirm the platform and `env.mlx_dist` of the
   published 1.49/2.54 rows — if they are macOS rows or predate
   weight-memory accounting, the published baseline itself needs
   re-measuring (H3).

## Audit basis

- Source: `overlay/mlx/backend/omarchy/allocator.cpp`,
  `device_local_activations.h`, `device.h`, `primitives.cpp` at
  `d75a3d0a` (the commit the reporter's wheel was built from); line
  numbers verified identical at `5d6718ffd5` (main).
- Score procedure: `receipts/2026-10-09-linux-vs-macos/score_bench.py`
  (same file at `d75a3d0a`).
- Reported data: issue #1385 body (peaks, tok/s, `mx.device_info()`
  block, kernel args). Cross-reference: omacom/linux-aurora#531.
