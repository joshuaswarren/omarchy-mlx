# G18G decode kernel lever hunt — all geometry/load levers FALSIFIED, no env lever moved decode (receipts-only)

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
A/B instead.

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

## 3. Roofline: decode shows no headroom vs the memory-rate bound

- `mx.sum` read: 93.2 GB/s @ 1 GiB, 103.6 GB/s @ 1.5 GiB (still climbing with size).
- Copy (r+w): 95.9 GB/s traffic @ 1 GiB.
- q4 GEMV N=151936 K=4096 probe-level 60.3 GB/s including the ~3.4 ms eval floor;
  marginal rate from the N sweep in #2521 is ~135 GB/s.
- Full decode streams ~4.3 GB of q4 weights per token in ~34 ms of kernel time
  (**~126 GB/s measured effective**) on top of ~3.2 ms of GPU-side dispatch
  launch latency (187 x ~17 us, #2524). Per-kernel GPU time is unavailable on
  this board (§1), so the per-family rate is inferred, not measured: if every
  affine-q4 GEMV family streams near the ~135 GB/s marginal rate from the N
  sweep in #2521, no single kernel's geometry can pull the token faster — only
  the total bytes or the launch latency could, and both are outside kernel
  reach here.

## 4. Screening: 13 env levers + default, token-identical on a degenerate probe, none positive

Two legs per lever, same wheel, env-switch only (`screening.jsonl` + per-leg json); the default arm ran in both screening passes (4 legs, 30 legs total):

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

All 30 legs produced `ids_sha256_16 = e783ff5c201d1dfd` (token-identical
greedy). Honest caveat: the 64-token greedy probe degenerated to a repeated
token (id 3409) on every leg, so identical ids prove the levers do not
perturb decode, not that decode quality is exercised — the identical ids are
a repetition, not varied text; no lever is parity-clean on varied output
until re-run on a prompt that does not degenerate. The
pipelined-load (P2) twins — the only untested lever class — are uniformly
negative on G18G, matching their G13C measurements. The lm_head route sweep
was already falsified in #2521/#2524.

## 5. A/B on the single best candidate — unbalanced schedule, same-host re-run

Lever: `MLX_OMARCHY_SWIGLU_R2S19` (0 vs 1) — the smallest screening delta
(-0.10%, second of 13 arms) and the only arm with a prior G18G admission
receipt (2026-12-11-g18g-swiglu-r2s19). Same wheel both arms. Intended
schedule: 1 untimed warmup (arm A) + `B A A B` x 3 = 13 legs, 512-token
prompt + 64 greedy tokens (`abba-legs.jsonl` per-leg rows,
`abba-summary.json`).

**Provenance note (added 2026-12-17):** the first-pass run's per-leg logs were
not retained — only the arm aggregates in the original `abba-summary.json`
survived (6 B + 5 A rates, one A leg unaccounted; preserved verbatim as
`abba-summary-first-pass.json`, first-pass aggregate +0.81% on the
screening prompt `e783ff5c201d1dfd`). The legs below are a **same-host
re-run on 2026-12-17** with the same schedule and shape, on wheel
`mlx_omarchy-0.32.4.dev202612170403+9fe37e0c0` — a different build than the
screening diag wheel (`...dev202612170816+diag.d826c74`), same performance
class (~25.2 tok/s default vs ~25.23-25.42) — and a **different prompt**,
so the ids hash is `ce9fad8561f6565d` (identical on all 13 legs) rather
than `e783ff5c201d1dfd`. The screening table (§4) and this A/B were not
measured on one build. Four A legs that returned empty output on the first
pass were re-run and appended as legs 10-13, **after every B leg had
finished** — the arms are therefore not fully time-interleaved and host
drift between the early B legs and the late A legs lands in the delta.
Every timed leg is listed in run order below; the schedule field in
`abba-summary.json` carries the same disclosure.

| order | arm | tag | timed | decode_tps | ids_sha256_16 |
|---|---|---|---|---|---|
| 1 | A | warmupA | no | 25.1259 | ce9fad8561f6565d |
| 2 | B | B1 | yes | 24.9206 | ce9fad8561f6565d |
| 3 | A | A1a | yes | 25.0852 | ce9fad8561f6565d |
| 4 | B | B1b | yes | 25.1814 | ce9fad8561f6565d |
| 5 | B | B2 | yes | 25.3498 | ce9fad8561f6565d |
| 6 | B | B2b | yes | 24.9300 | ce9fad8561f6565d |
| 7 | B | B3 | yes | 24.7741 | ce9fad8561f6565d |
| 8 | A | A3b | yes | 24.8880 | ce9fad8561f6565d |
| 9 | B | B3b | yes | 24.8133 | ce9fad8561f6565d |
| 10 | A | A1b (rerun) | yes | 24.9916 | ce9fad8561f6565d |
| 11 | A | A2a (rerun) | yes | 24.9474 | ce9fad8561f6565d |
| 12 | A | A3a (rerun) | yes | 24.2238 | ce9fad8561f6565d |
| 13 | A | A2b (rerun) | yes | 24.7701 | ce9fad8561f6565d |

| arm | timed rates (tok/s) | median |
|---|---|---|
| A `SWIGLU_R2S19=0` (6) | 25.0852, 24.8880, 24.9916, 24.9474, 24.2238, 24.7701 | 24.918 |
| B `SWIGLU_R2S19=1` (6) | 24.9206, 25.1814, 25.3498, 24.9300, 24.7741, 24.8133 | 24.925 |

- **median delta +0.03%** (mean +0.71%, B-vs-A; the mean is pulled by the
  appended leg A3a at 24.22 tok/s, 2.7% below the next A leg — exactly the
  drift exposure the unbalanced schedule creates) — below the +3.0%
  default-on bar and the +2.0% standing bar. FALSIFIED as a default-on
  lever. (The first-pass aggregate read +0.81%; the re-run agrees well
  inside the bar either way.)
- **token-identical on a degenerate probe: `ids_sha256_16 =
  ce9fad8561f6565d` identical on all 13 legs** — same caveat as §4: the
  probe degenerates to a repeated token, so this is non-perturbation
  evidence, not parity on varied output.

## Conclusion

On G18G, Qwen3-8B-4bit decode is 1 submit/token, 187 dispatches/token, and
runs at ~126 GB/s effective (~4.3 GB of q4 weights per ~34 ms of kernel time;
per-family rates inferred at the ~135 GB/s marginal rate, #2521 — per-kernel
GPU time is not measurable on this board); all 13 geometry/load-pipelining env
levers screen within
-4.5%..-0.1%, and the best one A/B's at +0.03% median (re-run; first-pass
aggregate +0.81%). The only remaining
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
- `abba-legs.jsonl` — per-leg A/B rows (order, arm, timed flag, rate, digest)
- `abba-summary.json` — A/B summary with per-leg detail and schedule disclosure
- `abba-summary-first-pass.json` — first-pass aggregate (per-leg logs lost; one A leg unaccounted)
