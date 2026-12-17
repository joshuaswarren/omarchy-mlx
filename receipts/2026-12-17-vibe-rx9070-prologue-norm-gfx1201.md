# 2026-12-17 vibe-rx9070: RADV GFX1201 admitted to the fused GatherDequantNormBF16 prologue — dispatch-count reduction 168 -> 167/token, 0-ULP, +5.43% median decode tok/s (12-leg ABBA, default-on) (RSI-1 #12799/#13295)

Date: 2026-12-17 (UTC). Host: jw14m2-linux (jwm2-linux, aarch64, AMD Radeon RX
9070 Navi 48 `0001:05:00.0` 1002:7550 rev c3, RADV GFX1201, Mesa 26.3.1-arch1.3,
`VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/radeon_icd.json`, USB4 eGPU).
Model: `models--nvythong--Qwen3.8-9B-Distill-mlx-4Bit` snapshot
`e827c31fbd588828f43180a87ab34415a6d8a4bf`, greedy via
`scripts/bench_decode.py --prompt "What is the capital of France?" --raw-prompt --tokens 64 --seed 0`,
`MLX_DISABLE_COMPILE=1`, `flock /tmp/m1-gpu.lock`, fresh process per leg. Host kept
>= 15G free throughout (15G at the tightest point after the build tree was
removed; 17G at end after temp cleanup). No worktree named `wt-*` on
jw14m2-linux (build worktree was `scratch/rx9070-fusion-build`); no
kernel/driver/boot changes — userspace dispatch-gate change only.

## Verdict

**Default-ON for RADV GFX1201, gate met.** Matched 12-leg interleaved ABBA
(b1 a1 .. b6 a6, 64 tokens, unprofiled): base median 65.53 -> candidate
median 69.09 tok/s = **+5.43% median** (mean +5.60%, paired-leg median
+5.71%); all 6 paired deltas positive (+7.74, +2.16, +1.43, +3.68, +9.62,
+9.07 %). 0-ULP parity across all 12 legs: every leg `ids_sha256_16 =
deea6e6347ce531d`, identical to clean main. Gate (>= +2.0% with 0-ULP on
all 12 legs) exceeded.

## Step 1 — mandatory profile-first (Coreglass xray / shaderstats equivalent)

`MLX_OMARCHY_GPU_PROFILE` NDJSON + `RADV_DEBUG=shaderstats` on the clean-main
diag wheel (`0.32.4.dev202612170200+diag.fe957bca4c`, venv `rx9070-main`;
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
`GatherDequantNormBF16` kernel (1 WG, 256 threads) was default-on only for
G14C/G13G/G18G (`prologue_norm_default_part`, device.h).

## Step 2 — the change (one lever, dispatch-count reduction)

`overlay/mlx/backend/omarchy/device.h`: `prologue_norm_default_part` now also
admits `"RADV GFX1201"`, so the fused GatherDequantNormBF16 prologue is
default-on on RX 9070. No kernel/shader changes; `MLX_OMARCHY_PROLOGUE_NORM`
still overrides on any part; prefill (nrows != 1) untouched. Re-pinned
`device.h` digest in `proofs/verify_pin.py` and in the kvarn-k4v2 parity
receipt `source_sha256` per the established pattern (f8411ea166).

Sides (wheels asserted distinct):
- B (base) = clean main wheel `0.32.4.dev202612170200+diag.fe957bca4c` (venv `rx9070-main`)
- A (candidate) = branch `vibe/rx9070-prologue-norm-gfx1201` `10993b0b69` wheel
  `0.32.4.dev202612170244+diag.10993b0` (venv `rx9070-fusion-cand`)

## Step 3 — dispatch-count proof (candidate, DEFAULT env, no override)

`MLX_OMARCHY_GPU_PROFILE` on the candidate wheel: steady decode =
**167 dispatches/token** (was 168), head = `GatherDequantNormBF16` with
`GatherDequantBF16` and `FastRmsNormAppleBF16` both gone; ids_sha256_16
`deea6e6347ce531d`. Env probe on the base wheel with
`MLX_OMARCHY_PROLOGUE_NORM=1` showed the same 167-dispatch fused head and
identical ids, confirming the fused kernel fires on GFX1201 (32-lane subgroup
admission + 256-thread WG caps all pass) and is bit-identical.

## Verification gates

- `scripts/ci/fused_parity_gate.py check`: 51 gated kernels, 4 tolerances — pass.
- `pytest tests/test_fused_parity_gate.py`: 21 passed.
- `proofs/verify_pin.py`: 13 pins match.

## Matched 12-leg interleaved ABBA (b1 a1 .. b6 a6), 64 tok/leg, unprofiled

| leg | b tok/s | a tok/s | paired delta |
|-----|---------|---------|--------------|
| 1 | 64.67 | 69.68 | +7.74% |
| 2 | 65.79 | 67.21 | +2.16% |
| 3 | 65.78 | 66.72 | +1.43% |
| 4 | 66.06 | 68.49 | +3.68% |
| 5 | 65.28 | 71.57 | +9.62% |
| 6 | 65.23 | 71.14 | +9.07% |

Median 65.53 -> 69.09 tok/s = **+5.43%**; mean 65.36 -> 69.02 = **+5.60%**;
paired-leg median **+5.71%**. All 12 legs `ids_sha256_16 = deea6e6347ce531d`.
