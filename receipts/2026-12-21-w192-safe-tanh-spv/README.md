# Workbook #192 safe_tanh: SPIR-V census + Coreglass xray receipts (2026-12-21)

Profile receipt for the DFlash2 port's item 4 (macOS-safe `tanh` guard). Host has
no GPU and the Vulkan driver here is lavapipe, so the profiled artifact is the
SPIR-V itself: every production `omarchy_shader` variant of the 22 touched `.comp`
sources compiled at HEAD ("old") and at the working tree ("new") with
`glslangValidator -V --target-env vulkan1.3 -DUSE_BF16=1` plus the per-variant
`-D` flags from `overlay/mlx/backend/omarchy/CMakeLists.txt`. 221 variants per
side, zero compile failures.

## Headline

- **140 / 221 variants byte-identical.** The helper only lands where a `tanh`
  site is actually compiled in.
- **81 changed variants, 195 `safe_tanh` call sites.** Every changed variant
  emits at least one real call site (no dead helper bodies).
- **Opcode audit:** the only removed instructions in any changed variant are the
  original `Tanh` `OpExtInst`s, each replaced by an `OpFunctionCall` into the
  shared `safe_tanh(f1)` body (`OpFOrdGreaterThan` on `|x| > 20` -> `sign(x)`
  select -> `Tanh` fallback). No other arithmetic moved; for all finite inputs
  the result is bit-identical, and `|x| > 20` previously produced `NaN` on Metal
  (`metal::precise::tanh` undefined outside the domain) instead of `+-1`.
- Growth is `+400..+700 B` of SPIR-V per changed variant (one shared function
  body plus per-site call/branch), `census.txt` has the per-variant table.

## Files

- `census.txt` — per-source and per-variant table (variants, identical, changed,
  call sites, `.spv` size deltas).
- `compile_rows.json` — per-variant old/new `.spv` sizes and sha256-16.
- `opcode_deltas.json` / `diff_audit.json` / `call_sites.json` — normalized
  `spirv-dis` opcode accounting behind the claims above.
- `vulkan-compile-stats-{old,new}.json` — `vulkan-compile-stats/1` receipts for
  `coreglass xray` (`python3 -m coreglass xray --diff old new` ingests them).
  Caveat: `compile_ms` is glslangValidator process wall time on a busy shared
  host — it bounds the per-variant compile cost but the old/new delta between
  runs is dominated by warm-up noise; the load-bearing fields are
  `spirv_bytes`/`spirv_sha16` per pipeline row.

## Scope

The Python-side items (raw `block_readout` tap, batch_size==1 guard, bounded
per-shard top-k) change no shaders; their verification is the applied-tree
check in `tests/test_w192_dflash2_warpgrid.py` plus a real
`scripts/apply-mlx-lm-patches.sh` run against a pristine mlx-lm 0.32.0 wheel.
The Metal `safe_tanh` patch (`patches/mlx-metal-safe-tanh.patch`) is verified by
`patch --dry-run` against the prepared `.work/mlx` tree; no Metal toolchain on
this host.
