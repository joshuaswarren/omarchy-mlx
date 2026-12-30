# mlx.lock audit vs upstream ml-explore/mlx#5126 (config-cache bug), and sdpa_prefill_select.h

Date: 2026-12-21 (Workbook #271 transfer tasking, Main 20:47 CST)

## Lock state

- `mlx.lock` pins `e3bfb832` (= upstream tag `v0.33.0`, archive sha256 `10301139…`).
- Upstream fix PR ml-explore/mlx#5126 ("Do not cache input-dependent defaults for
  gated delta chunking and SDPA padding") merged 2026-12-15 as `e9ad5296`.
- `compare(e3bfb832…e9ad5296)` = **behind by 25, fix not contained**; no upstream
  tag contains it (v0.33.0 == the pin, published 12-18 but cut before the fix).

## Verdict

1. The vendored tree carries the bug in **two Metal-backend files**:
   - `mlx/backend/metal/gated_delta_update.cpp`: `MLX_GATED_DELTA_CHUNK` default
     depends on sequence length T → first call on a thread pins the kernel for
     every later call (long-prefill-then-decode runs the chunked kernel per
     token; short-first pins the step-by-step kernel for long prefills).
   - `mlx/backend/metal/scaled_dot_product_attention.cpp`: `MLX_SDPA_PAD_HEAD_DIM`
     default depends on q/k lengths and mask → same first-call-wins caching.
2. Exposure: **macOS omarchy-mlx builds compile the Metal backend** → shipped
   macOS packages have the bug live (gated-delta models, SDPA padding paths).
   **Linux/Vulkan wheels are unaffected** — the Metal backend is not compiled.
3. `overlay/mlx/backend/omarchy/sdpa_prefill_select.h` is **clean**: it takes the
   env string as a per-call argument (`sdpa_bf16_fast_enabled(env, …)` compares
   with strcmp each call) and its automatic defaults are pure per-call functions
   of the inputs — no `config::get`, no cached input-dependent default anywhere
   in the overlay (grep over `overlay/` for `config::get`: zero hits).
4. Overlay is add-only: `scripts/prepare-mlx.sh` refuses an overlay path that
   already exists upstream, so the two upstream files **cannot be patched by
   overlay**. The only clean fix is a **mlx.lock bump** to a post-fix SHA.

## Recommendation

Bump `mlx.lock` to `e9ad5296` or later (with the archive sha256 recomputed) in a
dedicated supply-chain PR with the standard package qualification run — the 25
interim commits change more than the fix, so it must not ride a kernel PR. Until
then, macOS users hitting gated-delta/SDPA shape-ordering oddities should set
`MLX_GATED_DELTA_CHUNK` and `MLX_SDPA_PAD_HEAD_DIM` explicitly, which bypasses
the cached-default path entirely.
