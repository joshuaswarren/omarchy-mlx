# Inkling-2 rel-logits mask on the raw rel head: bit-identical to the head norm

Date: 2026-12-10. Machines: 16-inch M1 Max MacBook Pro (G13C), kernel `7.3.0-6-2-egpu-ARCH` (`linux-aurora
7.3.0.aurora6-1`), firmware OS 13.5, system firmware 26.6.2, m1n1 1.0.0b18-g3f0fcc9d; 13-inch M1 MacBook Pro (G13G),
kernel `7.3.0-6-1-ARCH` (`linux-aurora 7.3.0.aurora6-1`). Both run the Vulkan driver `vulkan-aurora
1:26.3.0_devel.20261207.236187.ea19aab59df4-3` (Borealis, API 1.4.363). Model: `mlx-community/Inkling-2-Mini-4bit`.
mlx-lm 0.32.0 with the fix tree's patch series.

## Change

#2108 (merged as b5386e32) lets `InklingRelLogitsMask2DNormBF16` read the raw rel head and its scale on the 40
sliding-attention layers and apply the ScaledL2Clip itself, so the mask no longer waits for the head norm. That
removes one dependent wave per sliding pass: 749 to 709 waves per decode token on the 16-inch M1 Max.

#2108 was not bit-identical. Its kernel formed `bf16(r * s * factor)` inside the per-key loop. The AGX compiler's
loop reassociation (`nir_opt_reassociate_loop`) moved the loop-invariant `factor` next to `r` and computed
`(factor * r) * s`, while the head norm computes `(r * s) * factor` (`nir-excerpt.txt`, from an
`AGX_MESA_DEBUG=shaders` dump on the 13-inch M1, `rn-dump.sh`). The two orders round differently for some rows. On
the 16-inch M1 Max, decode step 18 (48 keys), head 6, 10 rel values came out 1 ulp high, and 7 of 25 logits steps
differed from main; the greedy tokens were equal (`rn-ab.log`, `rn-bits.log`, `rn-diag.log`).

#2112 (merged as 001b22b8) computes `bf16(r * s * factor)` once per row: lane `d < Dr` writes it to shared memory
with the head norm's expression shape before the key loop, and the loop reads it. The loop has no product left to
reassociate. `tests/test_inkling_relmask_norm.py` adds the step-18 head-6 row (its raw r and scale bits, with a
one-hot projection row) as a boundary case.

## Builds

Release wheels built on the 13-inch M1 by `rb-build.sh` (`rb-rp1.log`, `rb-rp1b.log`; the first run's second
configure did not find `libvulkan.so` and the second run built the remaining commits):

| Side | Commit | Wheel |
|---|---|---|
| m (main) | cf9e151f | `mlx_omarchy-0.32.4.dev202612102146+cf9e151` (`1e9b9131a3074c49`) |
| n (#2108 head) | 041e06fb | `mlx_omarchy-0.32.4.dev202612102200+041e06f` (`b0f8ddadbb644263`) |
| f (#2112) | 8eba6d5b | `mlx_omarchy-0.32.4.dev202612102206+8eba6d5` (`1826651fb8c3dc6e`) |

8eba6d5b has the same tree as #2112's merged head 5cc343d9: 5cc343d9 is 8eba6d5b rebased onto b5386e32, and
`git diff 8eba6d5b 5cc343d9` is empty.

## Results

13-inch M1 (`rp-test.sh`, `rp-test.log`): `tests/test_inkling_relmask_norm.py` fails on n on the boundary case
`{'L': 1, 'S': 48, ...}` only (`rp-rel-n.log`) and passes on f (`rp-rel-f.log`).

16-inch M1 Max (`rp-ab.sh`, `rp-ab.log`):

- Waves per decode token (`rp-waves-*.log`): m 749, n 709, f 709; 1006 dispatches on each. f runs the raw-r mask
  on all 40 sliding layers, as n does.
- Bits (`probe_sbits.py`): f against m, 0 of 162 op cases and 0 of 25 logits steps differ, tokens equal
  (`rp-bits-mf.log`). n against m, 7 of 25 logits steps differ (`rp-bits-mn.log`).
- `rn_diag.py` on f compares both masks of every sliding-attention call over 24 decode steps: no call differs,
  `FIRST null` (`rp-diag.log`).
- Decode, one process per build in the order m, n, f, f, n, m, 3 prompts x 3 rounds x 64 tokens, the die cooled to
  80 C before each process (`rp-i-*.log`). Process medians in ms per token:

| Prompt | m (runs 1, 6) | n (runs 2, 5) | f (runs 3, 4) | f / m | n / m |
|---|---|---|---|---|---|
| chat | 18.500, 18.478 | 18.286, 18.354 | 18.306, 18.442 | 0.9938 | 0.9909 |
| code | 18.522, 18.534 | 18.274, 18.356 | 18.311, 18.385 | 0.9903 | 0.9885 |
| eng | 18.538, 18.490 | 18.327, 18.351 | 18.309, 18.479 | 0.9935 | 0.9905 |

Every f process is faster than every m process on every prompt. The f and n means differ by at most 0.055 ms per
token, less than the spread between f's own two processes. All 18 runs of each prompt produce one token digest.

## Files

- `rn-ab.sh`, `rn-ab.log`, `rn-bits.log`, `rn-diag.sh`, `rn-diag.log`, `rn_diag.py`: #2108 against main on the
  16-inch M1 Max.
- `rn-dump.sh`, `nir-excerpt.txt`: the two kernels' NIR for the rel product on the 13-inch M1.
- `rb-build.sh`, `rb-rp1.log`, `rb-rp1b.log`: the wheel builds.
- `rp-test.sh`, `rp-test.log`, `rp-rel-n.log`, `rp-rel-f.log`: the boundary test on the 13-inch M1.
- `rp-ab.sh`, `rp-ab.log`, `rp-waves-*.log`, `rp-bits-*.json`, `rp-bits-mn.log`, `rp-bits-mf.log`, `rp-diag.log`,
  `rp-i-*.log`: the 16-inch M1 Max run.
