# Receipt: G13C moe_decode_budget = 40000 — post-head-norm knee moved down (+6.6% Inkling decode)

Date: 2026-12-12. Hardware: Apple M1 Max (`Apple M1 Max (G13C C0)`,
32 GPU cores, MacBook Pro 16-inch), Linux `7.3.0-6-2-egpu-ARCH`, Borealis driver
Mesa 26.3.0-devel (`asahi_icd.aarch64.json`, renderD130). All bench
windows ran one-at-a-time on the built-in GPU under
`flock /tmp/m1-gpu.lock` with `VK_DRIVER_FILES` pinned to the Asahi
ICD; the B60 and 5060 Ti lanes held their own locks and were
untouched.

## Claim

`kBatchWorkCalibration` G13C row becomes `{80000, 15000, 40000,
20000}` — `moe_decode_budget` 160000 -> 40000. The field's optimum
tracks the per-token submission cost: 60000 won at ~29 ms/~1300-
dispatch decode tokens (receipts/2026-12-05-g13c-moe-decode-budget-
60000), 160000 won at ~21 ms/~1110 dispatches
(receipts/2026-12-09-g13c-moe-decode-budget-160000), and `4afd474`
(Inkling head-norm rework, Dec-10) made each decode token leaner
still, so the knee moved down a third time.

- Matched-wheel ABBA, Inkling-2-Mini-4bit (nvfp4 gather-MoE) decode,
  48-token windows in one process per arm (`rep.py` driver —
  per-process inits on this host are flaky under concurrent Vulkan
  probing from the B60/5060 lanes, so windows were measured
  in-process):
    - A (160000): 49.45, 49.46, 49.50, 49.68, 49.78, 50.04, 50.26,
      50.37, 53.28 -> median 49.78 tok/s
    - B (40000): 52.87, 52.90, 52.94, 53.00, 53.09, 53.12, 53.24,
      53.31, 53.36 -> median 53.09 tok/s
  Median +6.6% for 40000 (the clean 5-window block alone: 53.09 vs
  50.04, +6.1%). Greedy `ids_sha256_16` `5c9b72e7db8890c0` identical
  on all 18 windows.
- Env-proxy dose sweep (`MLX_OMARCHY_BATCH_WORK`, w99-softcap wheel
  `dd6d9084d2`, same Inkling model, ids identical on every leg):
  40000 ~53.5 tok/s peak, 60000 in the leading cluster, 20000/30000
  below, 80000/120000/160000/200000 all ~50-51. The flat override
  arms every budget at once, so it locates the knee but cannot
  isolate the field — the matched wheels above do that.
- Shared-field control, Qwen1.5-MoE-A2.7B-Chat-4bit (affine-Q4
  `GatherQmmQ4*` family) on the same A/B wheels, 12 windows per arm:
    - A (160000): median 95.55 tok/s
    - B (40000): median 94.66 tok/s (-0.9%)
  `ids_sha256_16` `a4abc311da85f9b0` identical on all 24 windows.
  The regression is consistent across both ABBA blocks and small;
  the row accepts it for the +6.6% nvfp4 gain. Note the row's
  `moe_q4_decode_budget=20000` was calibrated against
  `moe_decode=60000` — Qwen4-35B-A3B-oQ4e on the new value is
  unmeasured (model exceeds what was benched here); if the q15 delta
  is judged material, 60000 sits in the same Inkling plateau and
  preserves the old moe_q4 baseline.

## Provenance

- Wheel A (screen): `mlx_omarchy-0.32.4.dev202612120534+4afd474`,
  built on-box from unmodified main `4afd474` in a clean worktree,
  provenance `verified=match` per leg.
- Wheel B (row): `mlx_omarchy-0.32.4.dev202612120538+4afd474`, same
  tree plus the `{80000, 15000, 40000, 20000}` row edit only.
- Wheels staged via `MLX_OMARCHY_WHOLE_BUNDLE_DIR` pointing at the
  w99-softcap staged bundle dir (program-0.anec sha `13c74423...`);
  the `/tmp/bundle-src.whl` pin is wrong for this commit era and
  wheel-file extraction gives a manifest sha mismatch.
- `mlx_lm` `0.32.4.dev` from the oMLX pin
  `94cdcae13b266c337bcaca09b97b9c5a9c0e2cde` with the
  `patches/mlx-lm-0.32/` series applied (Inkling model classes).
- Harness: `scripts/bench_decode.py` path via `rep.py`
  (multi-window driver, `~/scratch/w7x-g13c/` on the host),
  `MLX_DISABLE_COMPILE=1`, 48-token windows with warmup, EOS
  suppressed. Models: `mlx-community/Inkling-2-Mini-4bit` (snapshot
  `9c0e2960609ba7cb40daf92c6f7bf8ed56e1dd62`) and
  `mlx-community/Qwen1.5-MoE-A2.7B-Chat-4bit` (snapshot
  `cf116003d120c4216cf008eba169f98b95bdf3ee`).
- Splitting is scheduling-only: every submission waits on this
  stream's previous completion, so greedy ids stay bit-identical —
  verified on every window above.
