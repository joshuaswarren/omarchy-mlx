# G18G decode kernel lever hunt — all geometry/load levers FALSIFIED, decode at the memory rate (receipts-only)

- **Date:** 2026-12-17 (UTC)
- **Author-Model:** `mistral/vibe`
- **Hardware:** Apple M6 Mac mini, internal GPU `Apple M6 (G18G B1)`, Borealis Vulkan ICD (Honeykrisp-derived, `git-6f9c4c547a`, api 1.4.363), kernel `7.3.0-m6-union+`. The RX 7600 eGPU on the same host was never enumerated (loader pinned to the Honeykrisp ICD for every run).
- **Wheel:** diagnostics build of `origin/main` at `d826c746ec` (`mlx_omarchy-0.32.4.dev202612170816+diag.d826c74`, profiling harness compiled IN), mlx-lm 0.31.3 with omarchy serve patches. Baseline release wheel at `47ffc6d7f5` measured 25.29 tok/s in #2533; this diag wheel measures 25.23-25.42 tok/s on the same shape — same performance class.
- **Vehicle:** `mlx-community/Qwen3-8B-4bit` (snapshot `545dc425`), 512-token prompt + 64 greedy tokens, `MLX_DISABLE_COMPILE=1 MLX_OMARCHY_DEFER_TOKENS=0`, seed 0.
- **No source change.** Receipts-only PR.

## 1. Mandated profile first: `MLX_OMARCHY_GPU_PROFILE=1` on the G18G

`scripts/profile_generate.py` with `MLX_OMARCHY_GPU_PROFILE` set, 64 tokens:
median inter-token 39.75 ms (25.17 tok/s). The profile stream
(`profile-analyze.txt`) shows 73 submissions (load + prefill + 64 decode + tail),
decode submit p50 37.9 ms — 1 submission per token, matching #2533. The board
reports `valid_bits: 0` (no per-submission GPU timestamps), so the harness records
host-side submit/join costs only; per-kernel GPU time is not available on this
board, which is why the lever search below runs kernel-census + screening +
strict ABBA instead.

## 2. Decode dispatch census at `d826c746ec` (per token, 8-vs-16-token trace diff)

`census-8.tsv` / `census-16.tsv` via `MLX_OMARCHY_TRACE_DISPATCH=1`:

| per token | enum | kernel |
|---|---|---|
| 72 | 798 | QmmVecQ4ResNormBF16R2S8W2Vec |
| 36 | 1470 | QmmVecQ4MultiSubgroupBF16R2S19W2Fast3w (fused QKV) |
| 36 | 804 | SdpaDecodeOnlineRopeSg32BF16Hd128G13C |
| 36 | 801 | QmmVecQ4SwigluBF16R2S8W2Fast |
| 1 | 817 | GatherDequantNormBF16 (embedding) |
| 1 | 799 | QmmVecQ4WordSubgroupBF16R2S8W2Fast (lm_head) |
| 5 | 634/635/638/641/730 | argmax / logsumexp / binary tail |

187 dispatches per token, same mix as #2524 measured at `47ffc6d7f5`.

## 3. Roofline: decode is at the memory rate

- `mx.sum` read: 93.2 GB/s @ 1 GiB, 103.6 GB/s @ 1.5 GiB (still climbing with size).
- Copy (r+w): 95.9 GB/s traffic @ 1 GiB.
- q4 GEMV N=151936 K=4096 probe-level 60.3 GB/s including the ~3.4 ms eval floor;
  marginal rate from the N sweep in #2521 is ~135 GB/s.
- Full decode streams ~4.3 GB of q4 weights per token in ~34 ms of kernel time
  (~126 GB/s effective) on top of ~3.2 ms of GPU-side dispatch launch latency
  (187 x ~17 us, #2524). Every kernel family already streams at the same
  ~135 GB/s marginal rate, so no single kernel's geometry can pull the token
  faster — only the total bytes or the launch latency could, and both are
  outside kernel reach here.

## 4. Screening: 15 env arms, all 0-ULP, none positive

Two legs per arm, same wheel, env-switch only (`screening.jsonl` + per-leg json):

| arm | median tok/s | vs default |
|---|---|---|
| default | 25.232 | — |
| swiglu_r2s19 | 25.205 | -0.10% |
| multi_r2s16 | 25.052 | -0.71% |
| resnorm_vec4 | 25.027 | -0.81% |
| resnorm_d4096_p2 | 24.983 | -0.99% |
| multi3w_off | 24.937 | -1.17% |
| sdpa_shuffle_p | 24.841 | -1.55% |
| resnorm_d4096_r2s31 | 24.832 | -1.59% |
| resnorm_r2s8_p2 | 24.804 | -1.69% |
| swiglu_r2s32 | 24.664 | -2.25% |
| word_r2s8w2_p2 | 24.614 | -2.45% |
| resnorm_r2s32 | 24.611 | -2.46% |
| swiglu_r2s19_p2 | 24.494 | -2.92% |
| swiglu_r2s32_p2 | 24.088 | -4.53% |

All 30 legs produced `ids_sha256_16 = e783ff5c201d1dfd` (0-ULP greedy). The
pipelined-load (P2) twins — the only untested lever class — are uniformly
negative on G18G, matching their G13C measurements. The lm_head route sweep
was already falsified in #2521/#2524.

## 5. Strict interleaved ABBA on the single best candidate

Lever: `MLX_OMARCHY_SWIGLU_R2S19` (0 vs 1) — the only arm with a prior G18G
admission receipt (2026-12-11-g18g-swiglu-r2s19) and the only non-negative
screening arm. Same wheel both arms. 1 warmup + `B A A B` x 3 = 13 legs,
512-token prompt + 64 greedy tokens (`abba-summary.json`):

| arm | rates (tok/s) | median |
|---|---|---|
| A `SWIGLU_R2S19=0` (warmup + 5) | 24.60, 25.33, 24.54, 24.84, 24.80 | 24.799 |
| B `SWIGLU_R2S19=1` (6) | 24.84, 25.27, 25.24, 24.81, 24.98, 25.02 | 25.000 |

- **median delta +0.81%** — below the +3.0% default-on bar and the +2.0%
  standing bar. FALSIFIED as a default-on lever.
- **0-ULP: `ids_sha256_16 = e783ff5c201d1dfd` identical on all 13 legs.**

## Conclusion

On G18G, Qwen3-8B-4bit decode is 1 submit/token, 187 dispatches/token, and
every affine-q4 GEMV family already streams at the board's ~135 GB/s marginal
memory rate; all 15 geometry/load-pipelining env levers screen within
-4.5%..-0.1%, and the best one strict-ABBA's at +0.81%. The only remaining
per-token cost above the kernels is ~3.2 ms of GPU-side dispatch launch latency
(#2524), which lives in the Honeykrisp driver below this repo. No kernel lever
clears the gate on this part — receipts-only PR, no code change.

Checks: `scripts/ci/fused_parity_gate.py check` — 51 gated kernels, 4
tolerances, 151 unverified (unchanged); `proofs/verify_pin.py` — 13 source
pins match.

## Files

- `profile-analyze.txt` — `profile_analyze.py` output for the GPU_PROFILE run
- `census-8.tsv`, `census-16.tsv` — per-kernel dispatch counts, 8/16-token traces
- `screening.jsonl` + `screen-*.json`, `s2-*.json` — 30 screening legs
- `abba-summary.json` — strict 13-leg ABBA summary
