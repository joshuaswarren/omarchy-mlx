# jw14m2-linux RX 9070 — stock-wheel gather ABBA (wG6)

Installed mlx-omarchy 0.32.4.dev202612151101+91d2d06; env MLX_OMARCHY_GATHER_QMM_COOPMAT16 only.
Artifacts: jw14m2 ~/scratch/wG6-jw14-9070-20261219T170355Z/ (FINAL_EXIT=0 on run2.log).

Microbench experts=32: 2.17x / 2.71x COOP vs scalar @ 512/2048 tokens.
Decode ABBA: Qwen3.8-2B 0-ULP speedup 0.992x; MoE 0-ULP 1.025x.

Wheel-pair next: pr2642 diag build started jw14m2 pr head 4a47a3b4171.

## Wheel pair (stock vs pr2642 diag wheel) — 2026-12-19, guard ticket lane-9070

pr2642 arm: jw14m2 ~/scratch/wG6-jw14-9070-pr2642-20261219T201639Z/
(wheel 0.33.0.dev202612191723+diag.4a47a3b; provenance verified=match; kernel bits
identical to PR head 95cb623391 per wAY's diff). Stock arm:
~/scratch/wG6-jw14-9070-wheelpair-20261219T174025Z/ (0.32.4.dev202612151101).

Bitwise parity (clean):
- gather digests identical between the wheels on all four (arm, size) combos:
  512 A f775bb46e37d3a8d, 512 B 6885a1bec3ff9fdc, 2048 A 6ed207c1422067f6,
  2048 B 0a4ba0574740ae4f; max_abs_diff A-vs-B 0.03125 on both wheels.
- decode ABBA ids identical within the wheel (0-ULP) and the token-stream
  digests equal the stock run's (2B 4c5b94aadaa3f20c, MoE d81e566d25843d99).

Speed (CONTAMINATED — not a claim): the guard receipt records FOREIGN-GPU-USED
pid 3774847 (test-backend-op, 179 s on the card) during the pr2642 run; the
stock run had FOREIGN-GPU count=0. Medians are therefore not comparable.
Minima, which are least sensitive to sharing: gather 512-token COOP arm
13.8 ms on pr2642 vs 19.0 ms stock (1.38x); 2048-token 47.8 vs 47.9 ms
(parity). A clean re-run is queued before any speed claim.

## Clean rerun (guard ticket g2642-pr2642-rerun-clean) - 22:11Z

pr2642 arm: ~/scratch/wG6-jw14-9070-pr2642-20261219T221116Z/
provenance: mlx-omarchy 0.33.0.dev202612191723+diag.4a47a3b
mx=0.33.0.dev202612191723+diag.4a47a3b verified=match harness=277b170
core.cpython-314-aarch64-linux-gnu.so=sha256:13f7ad0ae6852ee4
libmlx.so=sha256:c3487d577472bbba

Gather bench, same arm, stock wheel (0.32.4.dev202612151101+91d2d06) vs
pr2642 diag wheel. Arm A is the COOP path, arm B the scalar path:

| tokens | arm | stock median | pr2642 median | stock min | pr2642 min |
|--------|------|--------------|---------------|-----------|-------------|
| 512    | A    | 24.822 ms    | 17.223 ms     | 18.979 ms | 13.768 ms   |
| 512    | B    | 53.524 ms    | 56.595 ms     | 41.596 ms | 32.439 ms   |
| 2048   | A    | 55.699 ms    | 49.750 ms     | 47.874 ms | 46.727 ms   |
| 2048   | B    | 134.971 ms   | 137.934 ms    | 133.656 ms| 134.349 ms  |

- COOP gather on the pr2642 wheel: 1.44x faster at 512 tokens (median) and
  1.12x at 2048 tokens; the minima tell the same story (13.8 vs 19.0 ms).
  COOP-vs-scalar ratio 3.286x / 2.773x on pr2642 vs 2.156x / 2.423x on stock.
- The scalar arm is unchanged within noise (5.7% / 2.2% slower, minima
  tighter on pr2642), so the delta is the COOP path, not the wheel.

Parity (unchanged, exact): all four gather digests equal the stock run's
(f775bb46e37d3a8d, 6885a1bec3ff9fdc, 6ed207c1422067f6,
0a4ba0574740ae4f), max_abs_diff 0.03125 (reduction-order, identical on
both wheels), decode digests equal (2B 4c5b94aadaa3f20c, MoE
d81e566d25843d99) with ids identical within each wheel.

Decode ABBA: NOT CLAIMED. The rerun again carried a foreign GPU user
(FOREIGN-GPU-USED count=1, pid 3336561, comm test-backend-op, 59.6 s on
our own device) and the leg spread shows it: 2B legs 36-125 tok/s (pr2642)
against 121-146 tok/s (stock, FOREIGN count=0). The pr2642 medians
(2B A 77.61 / B 75.36 tok/s = 0.971x; MoE A 56.17 / B 38.86 = 0.692x)
therefore measure contention, not the wheel. Source of the contention:
lane wEM's ~/scratch/wEM-m2-apple-sustain.sh runs llama.cpp
test-backend-ops perf (MUL_MAT, FLASH_ATTN_EXT) on the same RX 9070.

Verdict: bit-exact parity and a measured 1.12x-1.44x COOP gather gain on
the pr2642 wheel; decode speed unproven until the RX 9070 runs solo.

## AUTHORITATIVE: solo same-session wheel pair - 2026-12-20T01:14Z

Clean window: guard logged FOREIGN-GPU-USED count=0, GPU holders 0 at
start and end (wEM's stray perf runs and the naked rx9070_vulkan_sweep
loop were stopped first; the host had also rebooted unattributed at
~00:40Z and was verified healthy). Both wheels ran back to back in one
session. Output: ~/scratch/wG6-jw14-9070-solo-20261220T011455Z/.

### This section supersedes the two sections above

The contaminated sessions above under-state the wheel's real win and
over-state the gather microbench delta. The clean numbers:

| leg | wheel | arm A (scalar) | arm B (COOP) | B/A | ids identical |
|-----|-------|----------------|--------------|-----|---------------|
| 2B decode tok/s | stock 0.32.4.dev202612151101 | 139.01 | 134.28 | 0.966 | yes (4c5b94aadaa3f20c) |
| 2B decode tok/s | pr2642 0.33.0.dev...+diag.4a47a3b | 134.69 | 128.60 | 0.955 | yes (4c5b94aadaa3f20c) |
| MoE decode tok/s | stock 0.32.4.dev202612151101 | 55.24 | 52.33 | 0.947 | yes (d81e566d25843d99) |
| MoE decode tok/s | pr2642 0.33.0.dev...+diag.4a47a3b | 74.18 | 76.22 | 1.028 | yes (d81e566d25843d99) |

- MoE decode end to end on Qwen1.5-MoE-A2.7B-Chat-4bit: +34% on the
  scalar arm (55.24 -> 74.18 tok/s) and +46% on the COOP arm (52.33 ->
  76.22 tok/s) with the #2642 kernel. The digest is unchanged
  (d81e566d25843d99), so the speedup is numerics-preserving.
- 2B dense decode: -3% (134-139 -> 129-135 tok/s), within run-to-run
  noise; the dense path is untouched by #2642.
- Gather microbench, same session: stock 2.167x / 2.722x (512 / 2048
  tokens), pr2642 2.218x / 2.733x - parity within noise. The 1.12x-1.44x
  gather delta reported from the contaminated session did NOT reproduce
  in the clean window; treat it as contention artifact, not a claim.
- Cross-wheel parity stays exact: all four gather digests and both decode
  digests equal the stock run's (f775bb46e37d3a8d, 6885a1bec3ff9fdc,
  6ed207c1422067f6, 0a4ba0574740ae4f, 4c5b94aadaa3f20c,
  d81e566d25843d99); max_abs_diff 0.03125 (reduction-order) on both
  wheels.

Final verdict: #2642 is numerics-preserving (0-ULP on every leg) and
worth +34% to +46% MoE decode on the RX 9070; dense decode is unchanged.
These independent solo numbers corroborate the merged receipt
(receipts/2026-12-19-rx9070-r5-gather-qmm-v2-radv.md), whose own claims
use clean DEV_RELEASE wheels.
