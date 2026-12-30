# vibe-rx9070-coalesce: submission-coalescing (weight-upload staging ring) on RX 9070 — 0-ULP parity, submissions 2137 → 337, but end-to-end NEGATIVE (-26.6%): receipts-only, ring stays opt-in (RSI-1 #12799 / #2498)

Host: jw14m2-linux (jwm2-linux, aarch64), AMD Radeon RX 9070 Navi 48
`0001:05:00.0` amdgpu, RADV GFX1201 via
`VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/radeon_icd.json`. Disk kept >= 22G
free; workspace `~/rx9070-coalesce` (never `wt-*`), cleaned after.

## Corrections, 2026-12-22

Checked against the raw logs in `~/rx9070-coalesce/results` on the host. The medians, submission
counts, token digests and ring sweep below all recompute exactly. These statements do not hold:

- **Baseline.** A (`326ed9a`) waited after every chunk. Main has used a two-slot ping-pong upload
  since #2658 (2026-12-20). The ring was not measured against it, so -26.6% is not a comparison
  with current main.
- **The ring is not on main.** Main reads neither `MLX_OMARCHY_WEIGHT_STAGING_RING` nor
  `MLX_OMARCHY_WEIGHT_UPLOAD_COALESCE`. The code is in #2499, where head `b42827cf4` reads only the
  first and needs a value above 2, not above 1.
- **Run order.** a1 b1 ... a6 b6 is ABAB, not ABBA. The wall times do not overlap: A 18.22 to
  18.53 s, B 24.86 to 25.24 s.
- **First table.** The run with 2144 submissions had 50 `batch_over_budget`. The 43 shown is from the
  later base run, whose total was 2137.

## What the n6 profile (omarchy-mlx#2498) actually measured

`MLX_OMARCHY_TRACE_DISPATCH=1` census on the production wheel
(`0.32.4.dev202612151101+91d2d06`), Qwen3.8-9B-Distill-mlx-4Bit, 256 tokens:
**2144 vkQueueSubmit total**, of which

| reason | count | phase |
|---|---|---|
| `inference weight upload` | 1829 | model load only (submit span 12.3s of the 17.8s) |
| `event_signal` | 264 | prefill + decode (~1/token) |
| `batch_over_budget` | 43 | prefill + decode |
| `float power startup probe` | 1 | init |

So the "2144 submissions / 256 tokens = 8.4/token" framing conflates the
**load phase** with decode: per decode token there are only ~1.2 submissions,
matching the p0-walltime receipt (decode is GPU-timeline-saturated,
~99.2% busy). The 16.2s-of-19.9s "inter-submission host gap" span is the
model-load weight uploads (1829 commit+vkQueueSubmit+host-join cycles,
~9.4 ms per ~2.5 MiB tensor — per-tensor host work, not per-submission gap
overhead: the 5 GB safetensors blob is fully page-cached, `cat` = 0.03s).

## Change

`Device::upload_weights` staging ring (default depth now 1 = legacy): K slots of
4 MiB let chunk copies record into the open command buffer and synchronize
only on ring wrap, on the encoder that recorded the pending slot, so a host
write never races a GPU read of mapped staging memory. Kill switches:
`MLX_OMARCHY_WEIGHT_UPLOAD_COALESCE=0`, `MLX_OMARCHY_WEIGHT_STAGING_RING=<n>`.

## Matched 12-leg interleaved ABBA (a1 b1 ... a6 b6, 2026-12-16T18:46Z)

- A = base origin/main `326ed9a` (`+diag.326ed9a`), B = branch with ring depth
  64 (the pre-flip default; `+diag.c849e96`), Qwen3.8-9B-4Bit snapshot
  `e827c31f`, `bench_decode.py --raw-prompt --tokens 256 --seed 0`,
  `MLX_DISABLE_COMPILE=1`, `flock /tmp/m1-gpu.lock`, fresh process per leg.
- **0-ULP token parity: PASS — all 13 legs `ids_sha256_16 = b09e484e74f4037d`.**
- RADV submissions (TRACE_DISPATCH census legs): A **2137** (1829 upload /
  264 event_signal / 43 batch_over_budget / 1 probe) → B **337** (28 upload /
  265 / 43 / 1). The coalescing works as designed.
- Decode tok/s: A median **69.71** vs B **69.35** = **-0.51%** (neutral).
- End-to-end wall (load+prefill+256 decode): A median **18.40s** vs B **25.07s**
  → end-to-end tok/s 13.91 vs 10.21 = **-26.6% — REGRESSION**.

## Ring-depth sweep (4-token load-dominated legs, patched wheel)

| arm | wall |
|---|---|
| legacy (`COALESCE=0`) | 14.81s / 14.73s |
| ring 4 | 15.12s |
| ring 16 | 19.35s |
| ring 64 | 21.40s / 21.50s |
| ring 256 | 21.81s |

Monotonic: deeper coalescing is strictly worse. Per-chunk load cost is
~9-10 ms in BOTH arms, i.e. it is per-tensor host work (allocation + staged
read + copy record), not the commit/wait round trip, so removing submissions
cannot recover it; batching copies only adds queueing.

## Decision: receipts-only, ring default = legacy (depth 1)

The >= +1.5% end-to-end gate at 0-ULP is NOT met (-26.6%). The branch keeps
the ring code opt-in (`MLX_OMARCHY_WEIGHT_STAGING_RING>1`) with the default
unchanged, so production behavior is bit-identical to main. Next RX 9070
levers are elsewhere: load-phase per-tensor host cost (allocator/weight
placement), and decode is already GPU-saturated (see
`receipts/2026-12-16-vibe-rx9070-p0-walltime-breakdown.md`).

## Gates

- `scripts/ci/fused_parity_gate.py check`: 51 gated kernels, 4 tolerances — pass.
- `proofs/verify_pin.py`: 13 source pins match (allocator.cpp, device.h pins
  updated; g14c kvarn receipt device.h digest refreshed).
- `pytest tests/test_fused_parity_gate.py tests/test_defer_tokens_guard.py
  tests/test_bonsai2_admission_pin.py tests/test_mlx_provenance.py`: pass.
- `bench_decode.py --self-test`: OK.
- llvmpipe ctest (`build-omarchy`, `MLX_OMARCHY_ALLOW_NON_APPLE=1`):
  `omarchy_fused_chain_tests` 150 cases / 11 failed — the SAME 11
  pre-existing llvmpipe failures documented for base `56474cef`
  (receipts/2026-12-16-vibe-rx9070-roletag-rx9070-abba.md); the failing cases
  are dispatch-count/bit-exact expectations, none touch the staging ring.
  `omarchy_runtime_tests` 99 cases / 6 failed — all pre-existing
  environment failures (calibration-table lookups and quarantine-ceiling
  checks that need a real device name; none reference upload_weights).
