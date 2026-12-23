# 2026-12-17: RADV GFX1201 fused GatherDequantNormBF16 prologue — dispatch-count reduction 168 -> 167/token, 0-ULP, strict true-ABBA +1.96% median (gate NOT met, receipts-only) (RSI-1 #12799/#13295)

Date: 2026-12-17 (UTC). Host: AMD Radeon RX 9070 eGPU (RADV GFX1201, Mesa
RADV, M2 Max Linux host; Navi 48 `0001:05:00.0` 1002:7550 rev c3, Mesa
26.3.1, `VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/radeon_icd.json`, USB4 eGPU).
Model: `models--nvythong--Qwen3.8-9B-Distill-mlx-4Bit` snapshot
`e827c31fbd588828f43180a87ab34415a6d8a4bf`, greedy via
`scripts/bench_decode.py --prompt "What is the capital of France?" --raw-prompt --tokens N --seed 0`,
`MLX_DISABLE_COMPILE=1`, `flock /tmp/m1-gpu.lock`, fresh process per leg. Host kept
>= 15G free throughout. No worktree named `wt-*` on the lab host (build
worktree lived under ~/scratch); no kernel/driver/boot changes — userspace
dispatch-gate change only.

## Verdict

**Receipts-only: the strict true-ABBA gate (>= +2.0% median) was NOT met, so
the default-on code change is reverted on this branch.** The fused prologue
remains env-gated (`MLX_OMARCHY_PROLOGUE_NORM=1` forces it on any part).

Strict true-ABBA (1 discarded warm-up pass, then exact order
`B A A B  B A A B  B A A B`, 12 measured legs, 256 tok greedy, SAME clean-main
diag wheel `0.32.4.dev202612170200+diag.fe957bca4c` toggling ONLY
`MLX_OMARCHY_PROLOGUE_NORM=0` (B) vs `=1` (A)):

- B median 69.0951 -> A median 70.4479 tok/s = **+1.958% median**
  (mean +1.104%, paired-leg median +1.214%); pair deltas +5.63, +6.59,
  -3.20, -5.38, -3.45, +7.03% (3/6 positive) — below the +2.0% default-on
  gate and only partly consistent with the profiled ceiling (inter-dispatch
  gaps bound pure launch/barrier savings at ~1.3%; the fusable head pair is
  2.6% of kernel time).
- **0-ULP parity across all 12 legs: every leg `ids_sha256_16 =
  b09e484e74f4037d`** (256-tok greedy digest).

The earlier 64-token 12-leg run on separate base/candidate wheels measured
+5.43% median (65.53 -> 69.09; all 6 paired deltas positive) — see git
history. The strict same-wheel true-ABBA at 256 tokens is the deciding
measurement and lands below the gate.

## Step 1 — mandatory profile-first (MLX_OMARCHY_GPU_PROFILE + RADV_DEBUG=shaderstats)

On the clean-main diag wheel (`0.32.4.dev202612170200+diag.fe957bca4c`,
code-identical to origin/main `7ecb940446` for the backend), 64-token decode.
Steady decode submissions: **168 dispatches/token, 143 barriers/token,
intra-submission gap sum 0.194 ms of 15.04 ms kernel time (1.3%)** — the
wave scheduler degenerates to a fully serial chain; per-token composition:
64 QmmVecQ4ResNormVec4BF16R2S32W2FastD4096P2 (29.3% GPU), 32
QmmVecQ4SwigluBF16R2S32W2FastP2 (26.7%), 24 QmmVecQ4MultiSubgroupBF16R2S15W2UpfrontFast4M
(14.1%) + 8 ...Fast3M (5.2%), 24 GatedDeltaDecodeConvNormBF16Sg32Fast (7.0%),
8 SdpaDecodeNativeRopeOutgateBF16Hd256 (8.2%), 1 GatherDequantBF16 (1.7%,
259 us, gx=2), 1 FastRmsNormAppleBF16 (0.9%, 131 us), 1 lm_head
QmmVecQ4WordSubgroupBF16R2S32W2 (6.2%), 5-kernel sampling tail (0.9%).
Dispatch barriers emitted=11041 skipped=2734 run-wide (gated mode default-on).
Headroom analysis: inter-dispatch gaps bound pure barrier/launch savings at
~1.3%; the fusable pair is the head GatherDequantBF16 + FastRmsNormAppleBF16
(2.6% of kernel time in 2 dispatches + 1 barrier) — the existing fused
`GatherDequantNormBF16` kernel (1 WG, 256 threads) is default-on only for
G14C/G13G/G18G (`prologue_norm_default_part`, device.h).

## Step 2 — the probed change (one lever, dispatch-count reduction; NOT default-on)

`overlay/mlx/backend/omarchy/device.h`: `prologue_norm_default_part` was
probed with `"RADV GFX1201"` admitted, making the fused GatherDequantNormBF16
prologue default-on on RX 9070. No kernel/shader changes;
`MLX_OMARCHY_PROLOGUE_NORM` still overrides on any part; prefill
(nrows != 1) untouched. Per the strict true-ABBA result above, this branch
keeps only this receipt — the device.h admission and its pin updates are
reverted (env probe remains available).

## Step 3 — dispatch-count proof (env-forced candidate, DEFAULT-off base)

`MLX_OMARCHY_GPU_PROFILE` with `MLX_OMARCHY_PROLOGUE_NORM=1` on the clean-main
wheel: steady decode = **167 dispatches/token** (was 168), head =
`GatherDequantNormBF16` with `GatherDequantBF16` and `FastRmsNormAppleBF16`
both gone; ids_sha256_16 unchanged, confirming the fused kernel fires on
GFX1201 (32-lane subgroup admission + 256-thread WG caps all pass) and is
bit-identical. The lever is real; its measured decode gain is below the
default-on gate.

## Verification gates

- `scripts/ci/fused_parity_gate.py check`: 51 gated kernels, 4 tolerances — pass.
- `pytest tests/test_fused_parity_gate.py`: 21 passed.
- `proofs/verify_pin.py`: 13 pins match (device.h back at the main digest;
  no code change on this branch).

## Strict true-ABBA leg table (256 tok greedy, same wheel, env toggle only)

Order `B A A B  B A A B  B A A B`; 1 warm-up pass discarded before leg 01.

| leg | arm | tok/s | ids_sha256_16 |
|-----|-----|-------|--------------|
| warmup | A(=1) | 66.9804 (discarded) | b09e484e74f4037d |
| 01 | B(=0) | 67.8852 | b09e484e74f4037d |
| 02 | A(=1) | 71.7086 | b09e484e74f4037d |
| 03 | A(=1) | 73.4261 | b09e484e74f4037d |
| 04 | B(=0) | 68.8883 | b09e484e74f4037d |
| 05 | B(=0) | 71.4775 | b09e484e74f4037d |
| 06 | A(=1) | 69.1871 | b09e484e74f4037d |
| 07 | A(=1) | 67.0136 | b09e484e74f4037d |
| 08 | B(=0) | 70.8263 | b09e484e74f4037d |
| 09 | B(=0) | 69.3019 | b09e484e74f4037d |
| 10 | A(=1) | 66.9147 | b09e484e74f4037d |
| 11 | A(=1) | 71.8181 | b09e484e74f4037d |
| 12 | B(=0) | 67.1028 | b09e484e74f4037d |

B median 69.0951, A median 70.4479 -> **+1.958% median**; B mean 69.2470,
A mean 70.0114 -> **+1.104% mean**; paired-leg median **+1.214%**
(pairs: +5.632, +6.587, -3.204, -5.383, -3.445, +7.027%).
