# w7r: resnorm-fold R2S8 QMM_W2_PIPE twin — RX 9070 fallback-tile fix

## Claim

`QmmVecQ4ResNormBF16R2S8W2VecFast` — the 256-lane fast resnorm-fold tile
used for **every non-2560 fold width** — runs the low-register serial
`Q4_ROWS` body: each iteration issues weight/scale/bias/x loads, waits,
then fmas. One DRAM latency in flight at a time. Measured 139.5 GB/s on
Qwen3.8-2B decode (D=2048), ~31% of kernel GPU time — the same
latency-bound profile w8Y's `QMM_W2_PIPE` fixed on the D4096 tile.

`QmmVecQ4ResNormBF16R2S8W2VecFastP2` is the same define set plus
`-DQMM_W2_PIPE`: primes iteration 0's loads, then issues wi_+1's
weight/scale/bias/x loads before wi_'s fma block — two iterations of
DRAM requests in flight. The `#elif defined(QMM_W2_PIPE) &&
defined(QMM_FAST_ONLY)` body already exists in qmm_vec.comp, explicitly
retargeted at this serial body: identical dot[]/acc[] fma sequence,
input_sum order and per-iteration quad order — 0-ULP by construction;
only load issue timing moves.

**Default ON for RADV GFX1201** (env `MLX_OMARCHY_RESNORM_R2S8_P2=0`
veto, =1 opt-in elsewhere) — the same gate shape as w8Y's D4096P2.

## Numbers (RX 9070 RADV GFX1201, Mesa, aarch64)

Same-process env-toggle ABBA — one process, 16 interleaved rounds
(0,1,1,0 ×4), `MLX_OMARCHY_RESNORM_R2S8_P2` flipped via putenv per round,
`MLX_OMARCHY_FOLD_PLAN_CACHE=0` so every eval re-plans. Greedy 96-token
decode, Qwen3.8-2B-mlx-4Bit (D=2048 resnorm), per-round output sha,
per-kernel GPU ticks via MLX_OMARCHY_GPU_PROFILE ndjson byte-offset
slicing. Under `flock /tmp/m2-gpu-9070.lock` on a quiet GPU.

| metric | serial (enum 802) | pipelined (enum 1647) |
|--------|-------------------|------------------------|
| calls/round | 4656 | 4656 |
| ticks/call | ~3427 | ~2988 (**−12.8%**) |
| wall tps | ~95.4 | ~98.0 (**+2.7%**) |
| interleaved pairs | — | **8/8 positive** |
| greedy digest | e92ea755241d | e92ea755241d (**identical**) |

Serial rounds: 95.11-96.38 tps. P2 rounds: 97.06-99.40 tps. Every P2
round beats every serial round — no overlap between arms.

## Why default-on for RADV only

w8Y's precedent: D4096P2 measured +1.8% wall on RADV and shipped
default-on for `RADV GFX1201` only; the G13C/G14C ABBA falsified the
same transform on Apple parts (resnorm-P2 −7.5% on M1 Max). The R2S8
tile is the non-2560 fallback on every part, so gating to the measured
part keeps unmeasured parts on the serial path. M2 Max G14C arm left
for a Mac lane (env `MLX_OMARCHY_RESNORM_R2S8_P2=1` opts in).

## Tests

- `test_fused_chain.cpp`: "eager q4 decode gemv residual+norm fold r2s8
  pipelined p2 variant is bit-exact" — k=n=2048,
  `MLX_OMARCHY_QMM_RESIDUAL_NORM=1` + `MLX_OMARCHY_RESNORM_VEC=1` +
  `MLX_OMARCHY_QMM_FAST_ONLY=1` (admits the fast tile on software
  devices too), `MLX_OMARCHY_RESNORM_R2S8_P2` 0/1 arms,
  `clear_fold_plan_cache` between arms, `expect_bit_exact`; kernel
  identity asserted when the serial arm dispatched R2S8W2VecFast.
- `test_capability_simulation.cpp`: "resnorm r2s8 pipelined p2 default
  part" — unset → ON for RADV GFX1201, off for G14C/llvmpipe; =1 opts
  any part in; =0 vetoes the RADV default.

## Methodology notes

- Same-process env-toggle ABBA only (process-per-leg banding is
  untrusted). `MLX_OMARCHY_FOLD_PLAN_CACHE=0` is what makes the toggle
  live: the gate is consulted at plan time, and the cache key does not
  include it. The flag is symmetric across arms, so per-kernel GPU
  ticks stay comparable; the extra host re-plan cost is in neither
  arm's kernel ticks.
- Commit `4e3123f` + diff; diag wheel
  `0.32.4.dev202612141756+diag.4e3123f`.
- 0-ULP: identical accumulation order by construction; verified by
  identical greedy digest across all 16 rounds plus the doctest arm.

Author-Model: devin/swe-2-high
