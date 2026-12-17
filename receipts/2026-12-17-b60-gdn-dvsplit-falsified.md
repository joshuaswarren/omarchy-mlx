# B60 (BMG G21) GDN DvSplit occupancy lever: FALSIFIED at +0.22% decode tok/s after porting it into the fused_chain fold, 0-ULP, engagement proven, 12-leg ABBA (RSI-1 #12799/#13295)

> **Erratum (2026-12-17).** Stage 3's release-wheel ABBA did not exercise the Split4 pair:
> on a release wheel built from the same patch, total backend dispatches under
> `bench_decode.py` are identical with `MLX_OMARCHY_GDN_DVSPLIT` unset, `=0` and `=1`
> (34,384 each), so both arms ran the fused kernel and the +0.22% is an A-vs-A noise
> measurement. Engagement was proven on a diagnostics wheel only. The lever is therefore
> **unmeasured on the release wheel**, not falsified there; the diagnostics-wheel result
> (pair slower per layer) and the no-op env flip on unpatched `main` still stand. Details:
> `2026-12-17-b60-decode-dispatch-floor/README.md`, section 8.

Wave 3 of the B60 Vulkan decode series after PR #2506 (R2S8W2 x-quad prefetch,
+3.10% default-ON) and PR #2508 (R2S16 x-prefetch, -1.22% falsified). Gate:
default-ON only if a matched 12-leg interleaved ABBA proves >= +1.5% decode
tok/s with 0-ULP parity on all 12 legs. Result: **+0.22%, gate not met ->
receipts-only; no code change is merged.**

The candidate admits BMG to `gdn_conv_dvsplit_default` (`device.h`), which
selects the `GatedDeltaDecodeConvNormSplit4BF16Sg32Fast` +
`GatedDeltaNormApplyBF16Sg32` pair. The pair is bit-identical to the fused
epilogue by construction (the norm-apply kernel replays the fused kernel's
exact stride-64..1 reduction order). The lever was tested twice:

1. as an env flip on unpatched `main`, where it silently no-ops (the pair has
   no dispatch site behind the fused_chain fold), and
2. after **adding that missing site to the fold** (appendix diff), where it
   engages, runs, and still earns nothing.

## Setup

Intel Arc Pro B60 (BMG G21, `xe` driver, Mesa ANV), Linux. Wheels were built
on a separate build machine (cp314, `MLX_OMARCHY_WHOLE_BUNDLE_WHEEL` sourced)
and copied over, keeping the benchmark host above its 15 G disk floor. Base =
`origin/main` at `9fe37e0c0` (includes #2506). Model Qwen3.8-9B-mlx-4Bit,
mlx-lm 0.31.3, `scripts/bench_decode.py --raw-prompt --tokens 48
--warmup-tokens 8 --seed 0`, GPU lock held per leg.

**The Intel ICD must be pinned by exact path.** On a boot that also exposes
the integrated Apple GPU, mlx defaults to that device. The wheel refuses a
non-matching pin, so every leg used
`VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/intel_icd.json` with
`MLX_OMARCHY_FOREIGN_ICD` set to the same full path, and every leg's JSON
record was checked for `device = Intel(R) Arc(tm) Pro B60 Graphics (BMG G21)`.

## Profile-first (mandatory before patching)

Captured with `MLX_OMARCHY_GPU_PROFILE` on a diagnostics wheel and summarised
with `coreglass xray`. Decode-phase findings:

- **Decode is GPU-bound, not host-gap-bound.** In-window GPU busy is about
  equal to decode wall time; in-decode gaps total < 0.4 ms. The inter-
  submission host-gap hypothesis from the RX 9070 series does not apply here.
- Kernel ranking (63-token window): `QmmVecQ4WordSubgroupBF16R2S16` 51.2%
  (249 dispatches/token), `GatedDeltaDecodeConvNormBF16Sg32Fast` 16.6%
  (24/token), `BinaryVecBF16` 7.7%, `FastRmsNormBF16` 5.9%. A second capture
  (24 tokens) reads 40.6% / 13.9% for the first two on a different window.
- Profiler caveat: per-dispatch timestamps plus barriers perturb scheduling,
  so profiled kernel times are not release performance. The e2e ABBA below is
  the honest measure.

## Stage 1: env flip on unpatched main is a no-op

With `MLX_OMARCHY_GDN_DVSPLIT=1` the profile records **0** Split4/NormApply
dispatches and the fused kernel still dispatching. On this model the GDN
conv+delta+norm dispatch is owned by the fused_chain fold
(`fused_chain.cpp`), and the DvSplit pair only exists at the standalone
`primitives.cpp` site. `binding_limit() >= 14` holds on ANV, so the gate is
not the blocker; the dispatch site is. An earlier ABBA of this env flip read
-0.05% with identical ids, which is what a no-op gives. That ABBA ran on a
diagnostics wheel (about 28 tok/s), so its tok/s are not release numbers.

## Stage 2: port the pair into the fold; engagement proven

The appendix diff mirrors the `primitives.cpp` site inside
`dispatch_gdn_eager_conv_fold` (same env var, same admission table, same
`binding_limit` guard, an `[Hv,128]` f32 `ssq` temporary, Split4 at grid
`Hv*4`, then NormApply at grid `Hv`) and adds `BMG` to
`gdn_conv_dvsplit_default`. `coreglass xray` over a same-prompt profiled leg
per arm (same wheel; A forces `MLX_OMARCHY_GDN_DVSPLIT=0`) shows the B arm
really runs the pair, and that the total dispatch count differs by exactly
32 tokens x 24 GDN layers = 768:

| arm | GDN decode kernels (spans, mean profiled time) | per layer |
|---|---|---|
| A (fused) | `GatedDeltaDecodeConvNormBF16Sg32Fast` 768, 264.5 us | 264.5 us |
| B (pair) | `...ConvNormSplit4BF16Sg32Fast` 768, 254.4 us + `GatedDeltaNormApplyBF16Sg32` 768, 34.8 us | 289.2 us |

The Split4 kernel alone is 3.8% faster than the fused kernel, but the extra
NormApply dispatch costs more than that, so the pair is **slower per layer**
in the profile. The profile perturbs the extra dispatch, so the e2e ABBA is
the deciding measurement.

## Stage 3: matched 12-leg interleaved ABBA (ABBA x3), pinned, release wheel

One patched release wheel; A arms `MLX_OMARCHY_GDN_DVSPLIT=0`, B arms env
unset (BMG admitted by default in the patch); GPU lock held per leg.

| arm | median tok/s | mean tok/s | legs |
|---|---|---|---|
| A (fused) | 44.233 | 44.223 | 44.272, 44.083, 44.467, 44.194, 44.406, 43.915 |
| B (pair) | 44.332 | 44.360 | 44.497, 44.271, 44.479, 44.359, 44.306, 44.245 |

Run order (B-A-A-B x3, one leg per column, tok/s; every leg
`ids_sha256_16 = d99fc44df1d9dcc5`):

| leg | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 | 11 | 12 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| arm | B | A | A | B | B | A | A | B | B | A | A | B |
| tok/s | 44.497 | 44.272 | 44.083 | 44.271 | 44.479 | 44.467 | 44.194 | 44.359 | 44.306 | 44.406 | 43.915 | 44.245 |

Delta **+0.22%** (median), +0.31% (mean). All 12 legs: device = BMG G21 and
`ids_sha256_16 = d99fc44df1d9dcc5` (0-ULP). A's own leg-to-leg range (43.92 to
44.47, 1.25%) is larger than the delta, so the difference is run-to-run noise.
Gate +1.5% not met. The 44.2 tok/s release baseline agrees with the #2506
receipt's 44.1.

## Corrections to the earlier version of this receipt

- Its tok/s (28.0) came from a diagnostics wheel and are not release
  performance; the release baseline is 44.2.
- Its claim that the pair "cannot engage on the live path" was true of
  unpatched `main` only; Stage 2 shows it engages once the fold has a branch.
- Its argument that the chain-off bound (-37.7% with `FUSED_CHAIN=0`) rules out
  porting into the fold did not follow: the port keeps the fold. Stage 2 and 3
  test that directly.
- A first pinned-less ABBA of this port ran on the integrated GPU, and its
  digest column compared a constant library hash, not the token ids. Both
  defects are fixed (exact-path pin, device check, `ids_sha256_16` per leg)
  and that run is discarded.

## Verdict

GDN DvSplit on BMG: **falsified**. It is reachable once ported into the fold,
bit-exact, and worth nothing (+0.22%, inside noise). Default list unchanged.
The B60 GDN decode kernel is not occupancy-limited in a way the 4-way Dv split
fixes. The remaining headroom is the #1 kernel (`QmmVec R2S16`, 40 to 51% of
decode GPU time), where the cheap 0-ULP levers (x-prefetch #2508, V-load
prefetch, register increase, R2S32, W2 pipe) are already falsified; a bit-exact
win there needs new kernel structure, not parameter flips.

Author-Model: anthropic/claude-sonnet-5-5

## Appendix: the patch that was measured (not merged)

```diff
diff --git a/overlay/mlx/backend/omarchy/device.h b/overlay/mlx/backend/omarchy/device.h
index 9e6cc80be..d2ad19609 100644
--- a/overlay/mlx/backend/omarchy/device.h
+++ b/overlay/mlx/backend/omarchy/device.h
@@ -1193,7 +1193,8 @@ inline bool gdn_conv_sg32_fast_default(const std::string& device_name) {
 inline bool gdn_conv_dvsplit_default(const std::string& device_name) {
   return device_name.find("G13C") != std::string::npos ||
       device_name.find("G13G") != std::string::npos ||
-      device_name.find("G17C") != std::string::npos;
+      device_name.find("G17C") != std::string::npos ||
+      device_name.find("BMG") != std::string::npos;
 }
 
 // Coalesced-state standalone GDN decode kernel (GatedDeltaDecodeBF16Sg32:
diff --git a/overlay/mlx/backend/omarchy/fused_chain.cpp b/overlay/mlx/backend/omarchy/fused_chain.cpp
index e04dfa2c6..6a72c2928 100644
--- a/overlay/mlx/backend/omarchy/fused_chain.cpp
+++ b/overlay/mlx/backend/omarchy/fused_chain.cpp
@@ -15587,13 +15587,73 @@ bool dispatch_gdn_eager_conv_fold(
   const ComputeKernel gdn_conv_kernel = pow2_heads
       ? ComputeKernel::GatedDeltaDecodeConvNormBF16Sg32Fast
       : ComputeKernel::GatedDeltaDecodeConvNormBF16Sg32;
-  encoder.dispatch_compute(
-      gdn_conv_kernel,
-      bindings,
-      params,
-      fold.hv,
-      1u,
-      1u);
+  // 4-way Dv-split pair (bit-identical; mirrors the primitives.cpp
+  // GdnConvDelta site): one workgroup per head idles half the GPU inside the
+  // dispatch at decode; the split restores occupancy and the norm-apply
+  // kernel replays the fused epilogue's exact stride-64..1 reduction order.
+  // MLX_OMARCHY_GDN_DVSPLIT=0 disables; admission follows the shared
+  // gdn_conv_dvsplit_default table.
+  bool dvsplit_pair = false;
+  if (gdn_conv_kernel == ComputeKernel::GatedDeltaDecodeConvNormBF16Sg32Fast) {
+    const char* dvsplit_env = omarchy::env_str("MLX_OMARCHY_GDN_DVSPLIT");
+    const bool dvsplit = (dvsplit_env != nullptr && dvsplit_env[0] != '\0')
+        ? (std::strcmp(dvsplit_env, "0") != 0)
+        : omarchy::gdn_conv_dvsplit_default(caps.device_name);
+    if (dvsplit && encoder.device().compute().binding_limit() >= 14u) {
+      // [Hv, 128] f32 per-row ov*ov partials for the norm-apply kernel.
+      array ssq(
+          Shape{static_cast<int>(static_cast<size_t>(fold.hv) * 128u)},
+          float32,
+          nullptr,
+          {});
+      ssq.set_data(allocator().malloc(ssq.nbytes()));
+      encoder.add_temporary(ssq);
+      std::array<ComputeBinding, 14> split_bindings{
+          binding(cs),
+          binding(qkv),
+          binding(cw),
+          binding(a_in),
+          binding(b_in),
+          binding(h0),
+          binding(node),
+          binding(hf),
+          binding(A_log),
+          binding(dt_bias),
+          binding(cso),
+          binding(ng),
+          binding(nw),
+          binding(ssq)};
+      encoder.dispatch_compute(
+          ComputeKernel::GatedDeltaDecodeConvNormSplit4BF16Sg32Fast,
+          split_bindings,
+          params,
+          fold.hv * 4u,
+          1u,
+          1u);
+      std::array<ComputeBinding, 4> apply_bindings{
+          binding(node),
+          binding(ng),
+          binding(nw),
+          binding(ssq)};
+      encoder.dispatch_compute(
+          ComputeKernel::GatedDeltaNormApplyBF16Sg32,
+          apply_bindings,
+          params,
+          fold.hv,
+          1u,
+          1u);
+      dvsplit_pair = true;
+    }
+  }
+  if (!dvsplit_pair) {
+    encoder.dispatch_compute(
+        gdn_conv_kernel,
+        bindings,
+        params,
+        fold.hv,
+        1u,
+        1u);
+  }
 
   fold.y_out = array(0.0f);
   fold.hf_out = array(0.0f);
```
