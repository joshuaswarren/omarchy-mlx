# Inkling-2 decode folds the post-attention conv-norm split into the o_proj GEMV: 48 fewer waves per token, bit-identical

Date: 2026-12-11. Decode: 16-inch M1 Max MacBook Pro (G13C), kernel `7.3.0-6-2-egpu-ARCH` (`linux-aurora
7.3.0.aurora6-1`), firmware OS 13.5, system firmware 26.6.2, m1n1 1.0.0b18-g3f0fcc9d, Vulkan driver `vulkan-aurora
1:26.3.0_devel.20261207.236187.ea19aab59df4-3` (Borealis, API 1.4.363). Model: `mlx-community/Inkling-2-Mini-4bit`.
Op tests: 13-inch M1 MacBook Pro (G13G), kernel `7.3.0-6-1-ARCH`, the same Vulkan driver.

## Change

Each of the 48 attention passes of an Inkling-2-Mini decode token ran three dependent dispatches after the attention
core:

1. the o_proj GEMV (`QmmVecQ4WordSubgroupBF16R2S4W2FastB1`),
2. the post-attention conv-norm split pass (`InklingPostAttnConvNormSplitSg32BF16`): the 4-tap causal conv, the
   residual add, the new conv state and the per-chunk sum-of-squares partials,
3. a depth-attention vec4 consumer (`DepthAttention{,Norm}Vec4ApplyFold*`) that applies the RMSNorm scale from the
   partials as it loads the row.

`QmmVecQ4WordSubgroupBF16R2S4W2FastB1ConvResEpi` runs step 2 as a per-column epilogue of step 1, with the split
kernel's expressions. The o_proj row is never written. The consumers (`DepthAttention{,Norm}Vec4ApplyFoldRecompute*`)
form the 9 chunk partials from the unscaled row in the split kernel's order before they apply the scale.

The split kernel adds the eight subgroup sums of a chunk in one inexact expression. Borealis compiles it in the order
0, 1, 2, 3, 7, 4, 5, 6 (`oc-nir-excerpt.txt`). The first head of this change (7fca9871) added them in the order 0 to 7
in the recompute, and the logits on the 16-inch left the unfolded ones at step 0, 1 and 2 of the three prompts
(`oc-ab1-7fca987.log`, `oc-flag3-7fca987.log`). aa308c09 writes the split kernel's sum `precise` in its compiled order
and the recompute in the same order. The ascending chunk sums of the ApplyFold consumers, the last-workgroup apply and
NormApply are `precise` too, because the driver reassociates two chunks of an unrolled remainder.

The kernels of the unfolded path compile to the same float operations as before the pin (13-inch dumps of the fold
test at 7fca9871 and aa308c09): the split kernel (26) and the last-workgroup apply (48) differ by one commutative
operand swap, and the ApplyFold consumers differ only in the two-chunk remainder, which a 9-chunk row does not take.

Arms in one venv with aa308c09's release wheel `mlx_omarchy-0.32.4.dev202612110546+aa308c0` (built on the 13-inch M1),
mlx-lm 0.32.0 and aa308c09's patch series (`oc-apply.log`): f is the default; o sets
`MLX_OMARCHY_INKLING_OPROJ_CONVRES=0`, which keeps the unfolded path.

## Results

`oc-ab.sh` phase 1 (`oc-ab1.log`) and phase 2 (`oc-ab2.log`):

- Waves per decode token (`oc-waves-f.log`, `oc-waves-o.log`): f 613, o 661. Dispatches: f 918, o 966. Per token, f
  runs `QmmVecQ4WordSubgroupBF16R2S4W2FastB1ConvResEpi` 48 times and the two recompute consumers 24 times each; o runs
  the plain GEMV and the split pass 48 times each and the ApplyFold consumers 44 times each. f runs those consumers 20
  times each, for the conv-norm folds this change leaves as they were.
- f against o along mlx-lm's prefill split, in one process, for the three decode prompts, the last prompt token and
  64 decode steps each (`probe_flag3.py`, `oc-flag3.log`): 0 of 65 logits steps differ on every prompt.
- Decode, one process per arm, 3 prompts x 3 rounds x 64 tokens, the die cooled to 80 C before each process, in the
  order f, o, o, f, f, o, o, f (`oc-i-1-f.log` to `oc-i-8-f.log`), then o, f, f, o, o, f, f, o (`oc-i-9-o.log` to
  `oc-i-16-o.log`). Process medians in ms per token, in run order (`ab_stats.py f o oc-i-*.log`):

| Prompt | f | o |
|---|---|---|
| chat | 18.052, 18.057, 18.068, 18.059, 18.051, 18.032, 18.077, 18.076 | 18.280, 18.275, 18.257, 18.286, 18.305, 18.156, 18.119, 18.242 |
| code | 18.073, 18.043, 18.059, 18.050, 18.010, 18.049, 18.041, 18.034 | 18.273, 18.271, 18.256, 18.286, 18.220, 18.118, 18.140, 18.141 |
| eng | 18.095, 18.057, 18.080, 18.095, 18.127, 18.006, 18.079, 18.086 | 18.328, 18.287, 18.265, 18.298, 18.255, 18.161, 18.157, 18.147 |

| Prompt | f median (8) | o median (8) | f / o | 95% bootstrap interval |
|---|---|---|---|---|
| chat | 18.058 | 18.266 | 0.9886 | 0.9875 to 0.9942 |
| code | 18.046 | 18.238 | 0.9895 | 0.9874 to 0.9950 |
| eng | 18.083 | 18.260 | 0.9903 | 0.9880 to 0.9963 |

The fold makes decode 0.18 to 0.21 ms per token faster, 1.0% to 1.1%. In phase 2 the load average rose from 0.4 to
2.1 (`oc-ab2.log`), and the last three o processes ran faster than the first five. All 16 processes gave one token
digest per prompt (`check_digests.py --across`), and the device reopened after each phase.

Op tests on the 13-inch (`oc-test.sh`, `oc-test3.log`): "eager o_proj GEMV folds the post-attention conv-norm split"
passed in five processes with fresh random inputs (105,248 assertions each) and once more with the Mesa shader cache
off. Its residual doubles per 32-channel subgroup, so the eight partials of a chunk span 2^14 and an order change
shows in the scale. "eager o_proj conv-norm fold replays or declines off its contract" and the NormApply and MoE
combine fold cases passed. In the whole suite (`oc-fc-all.log`) 105 of 116 cases passed. The 11 that failed are an
RMSNorm buffer-reuse case, four broadcast cases and six online-rope SDPA cases. None of them runs a kernel this change
touches.

## Files

- `oc-ab.sh`, `oc-ab1.log`, `oc-ab2.log`, `oc-apply.log`, `oc-waves-f.log`, `oc-waves-o.log`, `oc-flag3.log`,
  `oc-i-*.log`: the 16-inch run, with the venv and tree it builds.
- `oc-ab1-7fca987.log`, `oc-flag3-7fca987.log`: the first head, whose recompute added the eight subgroup sums in
  index order.
- `oc-test.sh`, `oc-test3.log`, `oc-fc-all.log`: the 13-inch op tests and the suite.
- `oc-nir-excerpt.txt`: the eight-term sums as the driver compiled them at 7fca9871 and aa308c09.
- `probe_flag3.py`, `wave_count.py`, `decode_steady.py`, `check_digests.py`, `ab_stats.py`: the probes the runs call
  and the statistics.
