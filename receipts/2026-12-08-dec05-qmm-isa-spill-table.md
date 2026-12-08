# DEC-05 leg: qmm_vec MULTI ISA/spill study on G13C — spill table (R20)

AGX shaderdb capture (`AGX_MESA_DEBUG=shaders,shaderdb` with
`MESA_SHADER_CACHE_DISABLE=true`), Apple M1 Max (G13C C0), jw16,
production wheel 0.32.4.dev202612031906+9a89fad90, Qwen3.8-9B
(Qwen3.8-9B-mlx-4Bit) decode, 512-token prefill + 8 new tokens per run.

Two runs, one per route:

- plain: `MLX_OMARCHY_MULTI_R2S16=0 MLX_OMARCHY_Q4_UPFRONT=0` — the
  plain `QmmVecQ4MultiSubgroupBF16R2S8W2` bodies.
- 3M upfront: `MLX_OMARCHY_MULTI_R2S16=1` — the
  `QmmVecQ4MultiSubgroupBF16R2S16W2UpfrontFast3M` bodies.

40 compute shaders compiled per run; the route-specific multi kernels
isolated by differencing the two runs' shader lists.

## Spill table (route-specific multi kernels)

| route | body | members | instrs | gprs | uniforms | loops | scratch | spills:fills |
|---|---|---|---:|---:|---:|---:|---:|---|
| plain R2S8W2 | low-reg K loop | 4 | 1253 | 69 | 218 | 4 | 0 | 0:0 |
| plain R2S8W2 | low-reg K loop | 3 | 947 | 69 | 178 | 3 | 0 | 0:0 |
| 3M upfront | UpfrontFast3M | 4 | 1016 | 63 | 134 | 4 | 0 | 0:0 |
| 3M upfront | UpfrontFast3M | 3 | 850 | 63 | 150 | 3 | 0 | 0:0 |

Full-capture check: all 80 compiled shaders across both runs report
`0 scratch` and `0:0 spills:fills` — no shader in either route spills.

## Verdict

**No over-spill kernel exists.** The DEC-05 hypothesis that the Multi
route loses bandwidth to register spills is false on G13C: both bodies
compile spill-free, and the 3M upfront form is the tighter compile
(63 gprs / 134-150 uniforms vs the plain body's 69 gprs / 178-218
uniforms) while carrying the hoisted-pointer incremental walk
(`wp[r] += 32`, `sp[r] += 8`, `xp += 64`). The measured QKV gap is
workgroup-count-limited (the DEC-05 receipt, jw16:
~/scratch/dec05-qkv-hoist/DEC05-receipt.md), not spill- or
indirection-limited; the profiled per-kernel bandwidth across the
route/geometry family (92.7-95.6 GB/s for the 32-col default, the best
of every measured arm) was reported to Main with the M1MD-1 lane's
5-pair ABBA and is not re-derivable from this capture.

## Capture provenance

- Scripts: jw16:~/scratch/wAQ-r20/capture_r20.sh; raw dumps
  jw16:~/scratch/wAQ-r20/dump-{plain,3m}.log (11.5 KB each, 40 shaders
  each).
- Routes forced via `MLX_OMARCHY_MULTI_R2S16` / `MLX_OMARCHY_Q4_UPFRONT`
  (kernel-flags.md rows); the route fingerprints were confirmed by the
  differencing above (no other multi kernels compiled per route).
