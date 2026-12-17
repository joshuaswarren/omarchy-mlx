# 2026-12-17 Navi 33 RADV: foreign-ICD compute watchdog-resets the union kernel — receipts-only, no code change (RX 7600 idle-debt order)

Date: 2026-12-17 (UTC). Host: an Apple M6 Mac mini (aarch64, 12 cores, a
vendor union kernel, AMD Radeon RX 7600 Navi 33 `0002:05:00.0` rev cf, RADV
NAVI33, USB4 eGPU beside the integrated Apple M6 G18G B1). 18G disk free at
start, 17G at end. No kernel, driver, module, or boot change was made — the
only variables were userspace Vulkan loader env and one benchmark process.

Base wheel: diagnostics build of current `origin/main` `b17bef9a5`
(`0.32.4.dev202612170322+diag.b17bef9a5`, cp314, built on a separate build
host in a clean detached worktree; `MLX_OMARCHY_WHOLE_BUNDLE_DIR` staged from
the shared bundle cache). Model: the staged 4-bit dense checkpoint, greedy,
`MLX_DISABLE_COMPILE=1`, `scripts/bench_decode.py` under the host GPU lock.

## Control: the Apple M6 G18G Borealis path is healthy on this host

Three 8-token smoke runs with the host default ICD (no loader override) —
`scripts/bench_decode.py --tokens 8 --seed 0 --temp 0` — decoded cleanly:

- decode 25.09 / 24.36 / 25.60 tok/s over 7 measured tokens (8 requested,
  EOS suppressed), prefill ~0.59 s, prompt 34 tokens
- `generated_ids sha256:d9c2901d940a4d7a` identical across all three legs
- provenance `verified=match` for the diag wheel

## Repro: first RADV compute submission correlates with a watchdog reset

One run with the foreign-ICD override that the RX 9070 receipts use on Navi 48
(the Navi 48 Linux host, `#2510` — same
`VK_ICD_FILENAMES=radeon_icd.json` pattern works there):

```
VK_DRIVER_FILES=/usr/share/vulkan/icd.d/radeon_icd.json   # radeon_icd.json is the only RADV ICD on this host
MLX_OMARCHY_FOREIGN_ICD=1
MLX_OMARCHY_ALLOW_NON_APPLE=1
MLX_OMARCHY_DEVICE_INDEX=0
MLX_DISABLE_COMPILE=1
scripts/bench_decode.py --tokens 8 --seed 0 --temp 0
```

The run never returned a rate. About five minutes after launch the host reset
under every live session (ssh clients saw `client_loop: send disconnect`);
the previous boot's journal ends at `watchdog0: watchdog did not stop!`
(03:30:16 local) with **no amdgpu hang, ring timeout, or oops line captured**
— all 77 amdgpu lines in that boot are boot-time init (`Initialized amdgpu
3.64.0`, union .ko re-stage, eGPU bind at 00:26-00:27). The box came back
healthy (`amdgpu` bound, no further resets).

## Reading

- The Navi 48 + RADV foreign-ICD path is proven on this repo (`#2510`
  completed a full 12-leg ABBA on the Navi 48 Linux host), but that host
  differs in GPU, kernel, and platform, so the failure is **not yet
  separated** between this host's union kernel, its Navi 33 eGPU, and the
  host platform.
- No kernel trace survived, so the root cause (amdgpu submit path, DART/union
  iommu interaction with a Thunderbolt eGPU, or the honeykrisp/foreign ICD
  switch itself) is unproven. What is recorded: one repro, hard reset, no
  log, healthy box afterwards.
- Per the order's fallback, no decode speedup is claimed for Navi 33: the
  profile step (`MLX_OMARCHY_GPU_PROFILE` + coreglass xray) cannot run on
  this host until the hang is root-caused, and no matched ABBA is possible.

## Open work item (owner: the driver lane, via Main)

A reproducible host reset is an open work item, not a closed lane. Follow-up
queued for Main's routing: one instrumented retry inside a per-run timeout,
with the capture knobs enabled for that boot only — `kernel.panic_on_oops=1`,
`amdgpu.lockup_timeout=5`, and a pstore/ramoops backend — so the next reset
leaves a trace instead of a silent watchdog path. This lane does not
self-schedule kernel-parameter experiments; the retry runs only with the
driver lane's ownership and a hard per-run timeout.

## What would re-open the lane

1. A kernel-side amdgpu hang trace from the instrumented retry above, or a
   reproducer on a non-union Navi 33 host.
2. Main's direction to retry with per-run cgroup/timeout isolation; this lane
   did not retry — a second unloggable reset risks the box and the hybrid
   workload it serves (idle-guard decode canary, G18G Borealis side).
