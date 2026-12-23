# GFX1201 (RADV, AMD Radeon RX 9070) fence step-cap ladder, 2026-12-17

Purpose: pick the `_OMARCHY_FENCE_STEP_CAP_BY_DEVICE` row for RADV GFX1201
from measured rungs, profile-first on clean `origin/main`. RSI-1
#12799/#13295 prefill pivot: single-token 9B GEMV micro-levers are mined
out (<1.2% or non-0-ULP), so this receipt measures prompt prefill
(M=512/2048) on Qwen3.8-9B-4Bit and attacks the largest remaining prefill
cost: the default 64-token fence step cap that GFX1201 never got lifted
from.

## Result

Raising the GFX1201 prefill fence cap from 64 to 512 speeds prefill by
+58% to +67%: +66.6% at N=512 and +57.9% at N=2048 in the ladder below (same
wheel, `FENCE_CAP` override, 3 reps each). The strict interleaved ABBA
below measures the same change at +129.8% (N=512) and +162.6% (N=2048). The
two were separate harnesses (the ladder with the `FENCE_CAP` override, the
ABBA with a patched wheel against a main venv) and both arms moved between
them (the ladder's cap-64 arm 446 and 477 tok/s, the ABBA's 692 and 794), so
the two are reported here as a range, +58% to +163%, and are not reconciled:
until one run uses the same wheel and venv for both, treat the ladder as the
conservative figure. Greedy ids were identical on this prompt
at every rung and every leg; the longest single GPU submission was 25.2 ms
against the 1000 ms drm_sched timeout.

## Setup

- omarchy-mlx `7bc2eac15c` (clean `origin/main`), diagnostics wheel
  `0.32.4.dev202612170527+diag.7bc2eac` (per-dispatch VkQueryPool harness
  compiled IN), mlx_lm pinned `94cdcae13` + the repo patch series,
  `MLX_DISABLE_COMPILE=1`, GPU lock held per leg.
- Model: `nvythong/Qwen3.8-9B-Distill-mlx-4Bit` (9B 4-bit, GDN layers),
  fixed prompt = one seed sentence repeated to exactly N tokens,
  greedy (temp 0, EOS suppressed), 16 decode tokens recorded per leg.
- Part: AMD Radeon RX 9070 eGPU, RADV GFX1201, Mesa 26.3.x, Vulkan
  apiVersion 1.4.363, 16 GiB device-local heap.
- Profile env per leg: `MLX_OMARCHY_GPU_PROFILE=<ndjson>` +
  `MLX_OMARCHY_GPU_PROFILE_LABEL`, `RADV_DEBUG=shaderstats`.

## Clean-main profile (the bottleneck, measured first)

Prefill-512: 446.4 tok/s median (3 reps); prefill-2048: 476.9 tok/s.
Per-dispatch GPU profile of one prefill-2048 run (95348 dispatches,
5123 submissions, 1833 joins):

- GPU busy fraction 41.3% (12.19 s busy / 29.53 s span): the wall clock is
  host-side, not kernel-side.
- Inter-submission gaps: 3293 gaps totalling 20.94 s, p50 1.139 ms —
  one ~1.14 ms host stall per submission, the chunk-boundary tax.
- Join waits: 1833 joins totalling 14.28 s, p50 11.07 ms per join —
  every 64-token chunk pays a full eval sync.
- Top kernel: `QmmPrefillQ4Coopmat16NaxV2M128K32BF16` 58.0% of GPU time
  (7.07 s / 23328 dispatches, mean 303 us). At m=64 chunks the M128 tile
  runs half-empty; the coopmat16 floor of 64 (already default for
  GFX120*) fires, but each chunk still re-pays ~50 submissions and an
  11 ms join.
- Longest single GPU dispatch 3.08 ms; longest single submission's GPU
  span 25.0 ms — the 1000 ms drm_sched fence has 40x margin even at the
  largest rung.

Diagnosis: with the fence cap at the unlisted-part default 64, a 2048-token
prompt is 32 chunk evals; the speed lever is the chunk size itself, not
any kernel.

## Ladder (unprofiled wall, FENCE_CAP override, 3 reps each)

| N | cap 64 (main) | 128 | 256 | 512 | 1024 | 2048 |
|---|--------------|-----|-----|-----|------|------|
| 512 | 446.4 | 688.2 (+54.2%) | 714.0 (+60.0%) | **743.5 (+66.6%)** | 742.7 (+66.4%) | 687.5 (+54.0%) |
| 2048 | 476.9 | 802.9 (+68.3%) | 748.4 (+56.9%) | 752.9 (+57.9%) | 758.7 (+59.1%) | 750.8 (+57.4%) |

Greedy `ids_sha256_16` identical at every rung of both N:
`d9ae916329303124` (512), `13a235656a13a1d2` (2048): greedy ids identical on
this prompt (one sentence repeated to N tokens, 16 greedy tokens). That is a
weak probe of chunk-size numerics: the G17C ladder
(`receipts/2026-12-16-g17c-fence-ladder.md`, Decode numerics) saw ids change
with chunk size after a prefill-2048, so this is not a proof the cap move is
numerically neutral on other prompts.

Profiled rungs (harness ON) for fence safety: longest single GPU submission
25.2 ms at cap 512 (N=2048), 25.3 ms at cap 1024, 25.0 ms at cap 2048
(single-chunk 2048 prefill) — all >= 39x under the 1000 ms drm_sched
timeout; zero fence/fault lines in every RADV log; allocator peak
5.05 GiB at N=2048 (weights ~4.7 GiB + scratch), no OOM at any rung.

## Strict interleaved ABBA (the lever vs clean main)

1 warmup + (B A A B) x 3 per N, B = main venv (cap 64), A = same wheel
with only the `("GFX1201", 512)` row added to the fence-cap table.
13 legs per N, all exit 0.

| N | B med tok/s | A med tok/s | median delta | ids_sha256_16 (all 13 legs) |
|---|-------------|-------------|--------------|------------------------------|
| 512 | 691.63 | 1589.27 | **+129.79%** | d9ae916329303124, identical |
| 2048 | 794.39 | 2086.30 | **+162.63%** | 13a235656a13a1d2, identical |

Per-pair deltas N=512: +170.61 / +103.36 / +129.79%; N=2048: +158.19 /
+169.33 / +165.10%. Both arms run faster here than in the ladder (each ABBA
leg is a fresh single-rep process after the warm leg), but that does not
explain why the relative gain is 2x to 3x the ladder's for the same change.
The ABBA is the upper end of a range with the ladder, not a replacement for
it, until the two are reconciled on one wheel and venv.

## Decision

Ship `("GFX1201", 512)` default-on. 512 is picked for N=512, where it is
the best ladder rung (+66.6%, ABBA +129.8%), and for fewer chunks on long
prompts. It is not shown to be best at N=2048: the ladder has cap 128 at
802.9 tok/s (+68.3%) against cap 512 at 752.9 (+57.9%), 6.6% apart on 3
reps, and the ABBA did not test 128. The longest GPU submission is 25.2 ms
against the 1000 ms fence (39x margin) and greedy ids are identical on this
prompt at every measured rung. 512 (not 1024) keeps 2048-token prompts at 4
chunks and 8192-token prompts at 16 (cap 128 would be 16 and 64), holding the
per-chunk submission count moderate while capturing most of the measured win.

## Gates

- `tests/test_mlxlm_prefill_step.py`: 63 passed, 1 skipped (both patch
  variants apply with `--fuzz=0`; FULL_TABLE + RX 9070 case pinned).
- `python3 scripts/ci/fused_parity_gate.py check` -> exit 0.
- `python3 proofs/verify_pin.py` -> 13 source pins match, exit 0
  (no C++ source touched; the lever lives in the mlx-lm patch series).
