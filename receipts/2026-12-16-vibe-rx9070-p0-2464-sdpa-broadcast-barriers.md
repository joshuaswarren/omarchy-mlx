# P0 #2464 attack on jw14m2-linux RX 9070: call_chain early-kick benchmarked (falsified again) + SDPA decode rope/norm+max+expsum broadcast barrier elimination (-4 barriers/dispatch, 0-ULP, default-on)

Date: 2026-12-16. Host: jw14m2-linux (AMD Radeon RX 9070, RADV GFX1201,
0001:05:00.0), fresh worktree off `origin/main` `dc2c56587` (#2476),
branch `vibe/rx9070-p0-2464`. Diag wheels (MLX_OMARCHY_GPU_PROFILING=ON):
base `0.32.4.dev202612160949+diag.dc2c565` (libmlx.so sha256 `07c40687454c…`),
after `0.32.4.dev202612161025+diag.dc2c565` (libmlx.so `d2a0f9b971f9…`) —
two builds, same tree + one shader. Bench: `scripts/bench_decode.py`,
Qwen3.8-9B-Distill-mlx-4Bit, prompt "What is the capital of France?"
--raw-prompt, MLX_DISABLE_COMPILE=1, VK_ICD_FILENAMES=radeon_icd.json,
256-token legs under flock /tmp/m1-gpu.lock.

## Part 1 — #2464 opt-in early-kick knob (`MLX_OMARCHY_CHAIN_KICK_EARLY=1`), benchmarked on RX 9070

Same binary both arms (env-only A/B on the base wheel), 9B dense and
Qwen1.5-MoE-A2.7B-Chat-4bit MoE:

- 64-token profiles (MLX_OMARCHY_GPU_PROFILE + RADV_DEBUG=shaders):
  9B base 131.53 ms vs early 132.76 ms kernel-total (noise); MoE base
  246.77 vs early 248.55 ms (noise). Per-kernel rows identical within
  noise; submissions 1944/1944 (9B), 14177/14177 (MoE) — the knob never
  changes submission count on this device.
- Kick census (`MLX_OMARCHY_REPLAY_DEBUG=1` + early=1, 9B 64 tokens):
  0 `[chain_kick]` lines — the fence-driven early kick never fires; the
  chain already commits at the GFX1201 budget boundary on every copy
  (same census as the #2464 receipt).
- 12-leg interleaved ABBA (b/e pairs, 256 tokens, 9B): b mean 71.40 /
  e mean 70.73 tok/s; pair deltas -0.0, -2.8, +8.5, -2.7, -3.4, -4.7 %
  (mean -0.84%, median -2.75%) — no gain. 64-token spot runs:
  57.31 vs 56.66 tok/s; MoE 40.20 vs 39.94 tok/s.
- Parity: every leg on both arms ids_sha256_16 `b09e484e74f4037d`
  (9B) / `fc9e0134659b05e4` (MoE).

Verdict: early kick stays opt-in/off on RX 9070 — third independent
confirmation (profile, census, ABBA) that it fires zero times and
measures no gain there. The remaining 9B decode GPU time is QmmVec
family (~79% of the kernel window) and the command-buffer barrier
count is already wave-minimized (wave_sched default-on; ~1 barrier per
dispatch because the per-token chain is serial).

## Part 2 — shipped change (shader-only, default-on, 0-ULP)

`overlay/mlx/backend/omarchy/shaders/sdpa_decode_native_rope.comp`
(`SdpaDecodeNativeRopeOutgateBF16Hd256`, default-on for RADV GFX1201
hd256 decode): on the 32-lane (`apple`) path, three shared-memory
write+barrier+read roundtrips of an 8-partial cross-subgroup combine
are replaced by every-subgroup-replays-the-same-reduction, and the
exp-sum total is distributed with `subgroupBroadcast` instead of a
`s_qrow[0]` store + barrier:

1. `rope_norm_row` (Q and K rows): the second `subgroupAdd` now runs in
   every subgroup with lanes 0..7 = `s_parts[0..7]`, lanes 8..31 = 0.0
   (exact pad for a non-negative sum), so every lane holds `row_sum`
   directly; the `s_tree[0]` write + barrier + read drops. 2 barriers
   saved per dispatch.
2. Row-max phase: same replay for `subgroupMax` (lanes 8..31 pad with
   -inf, which max discards exactly; IEEE max is order-independent).
   1 barrier saved.
3. Exp-sum tree: after the cross-subgroup shared levels, each subgroup
   loads the column sums via `s_qrow[gl_SubgroupInvocationID]` (subgroup
   0 saw exactly `s_qrow[thread]` before) and the shuffle-tree guards
   use the lane-in-subgroup id, so every subgroup's lane 0 reduces to
   the identical total; `subgroupBroadcast(v, 0u)` hands those bits
   verbatim to all 256 lanes, replacing the `s_qrow[0]` store +
   barrier + read. 1 barrier saved.

Static SPIR-V OpControlBarrier count (glslangValidator -V -Os
vulkan1.3): 28 -> 24 (the executed 32-lane path drops 4 barriers per
dispatch; the non-32-lane/llvmpipe branches are untouched and keep the
full shared trees, so non-32-lane devices are unaffected). Adds
`GL_KHR_shader_subgroup_ballot` (required for `subgroupBroadcast`).

Bit-exactness: subgroupAdd/Max/Broadcast move bits through the same
per-subgroup reduction tree with the same lane layout, so the results
are bit-identical to the old subgroup-0-only + shared-broadcast path.
First attempt broadcast the exp-sum total per-subgroup from each
subgroup's own lane 0 (garbage in subgroups 1..7) and diverged
(ids `76a4a5d2a19afe75`); fixed by loading column sums with the
lane-in-subgroup id and guarding the adds with it — after which all
parity checks below pass.

## Verification (RX 9070)

- Op-level: `scripts/check-sdpa-decode-exact.py` SDPAHASHALL
  `128cd8a8d6af533a792ac39d` identical on base and after wheels
  (21 context lengths x 5 seeds).
- 12-leg interleaved ABBA, 256-token legs, 9B (b1 a1 .. b6 a6):
  B 69.52, 66.94, 70.31, 69.00, 67.74, 67.11 (mean 68.44, med 68.37);
  A 68.65, 73.83, 69.11, 71.97, 68.15, 73.12 (mean 70.81, med 70.54);
  pair deltas -1.3, +10.3, -1.7, +4.3, +0.6, +9.0 % (mean +3.53 %,
  median +2.45 %). Every leg on both arms ids_sha256_16
  `b09e484e74f4037d` — 0-ULP exact greedy parity.
- 64-token profile pair (second run, quiet): SdpaDecodeNativeRopeOutgateBF16Hd256
  8.093 -> 6.536 ms (-19.2%, 560 dispatches each); GPU kernel window
  115.94 -> 113.51 ms (-2.1%). First profile pair was ambient-noise
  dominated (8.023 vs 8.729); the second pair matches the ABBA.
- Gates: `python3 proofs/verify_pin.py` 11/11 pins match (exit 0, no
  pinned header touched — shader-only diff); `python3
  scripts/ci/fused_parity_gate.py check` exit 0 (no new ComputeKernel);
  `python3 -m pytest tests/test_fused_parity_gate.py` 21 passed.
