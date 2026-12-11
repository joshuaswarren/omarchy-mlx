# Inkling-2 decode runs the post-MLP MoE combine and conv-res split pass as an epilogue of the expert output GEMM: 37 fewer waves per token, bit-identical

Date: 2026-12-11. Decode: 16-inch M1 Max MacBook Pro (G13C), kernel `7.3.0-6-2-egpu-ARCH` (`linux-aurora
7.3.0.aurora6-1`), firmware OS 13.5, system firmware 26.6.2, m1n1 1.0.0b18-g3f0fcc9d, Vulkan driver `vulkan-aurora
1:26.3.0_devel.20261207.236187.ea19aab59df4-3` (Borealis, API 1.4.363). Model: `mlx-community/Inkling-2-Mini-4bit`.
Op tests: 13-inch M1 MacBook Pro (G13G), kernel `7.3.0-6-1-ARCH`, the same Vulkan driver.

## Change

Each of the 44 nvfp4 MoE passes of an Inkling-2-Mini decode token ran three dependent dispatches after the gate and
up projection:

1. the expert output GEMM (`GatherQmmNvfp4L8S8R2BF16`, 8 index rows by 2304 channels, 288 workgroups),
2. the post-MLP conv-res split pass with the MoE combine folded in (`InklingPostMlpConvResSplitCombineSg32BF16`):
   per channel the routing-weighted sum of the 8 expert rows, the 4-tap conv, the residual add, the new conv state and
   the per-chunk sum-of-squares partials,
3. a depth-attention vec4 consumer (`DepthAttention{,Norm}Vec4ApplyFold*`) that applies the RMSNorm scale.

`GatherQmmNvfp4L8S8R2ConvResEpiBF16` runs step 2 as an epilogue of step 1. One workgroup takes 8 channels, and its
subgroup s computes index row s with the plain kernel's loads, order and bf16 rounding. The rows meet in shared memory,
and one invocation per channel forms the combine and runs the split pass's conv, residual, normed-row and new-state
stores with the split kernel's expressions. The expert rows and the partials are never written. The consumers are the
recompute variants from #2130 (`DepthAttention{,Norm}Vec4ApplyFoldRecompute*`), which form the 9 chunk partials from
the unscaled row in the split kernel's order. The fold takes the sites where the NormApply fold owns the conv-res: 37
of the 44 nvfp4 passes. The 7 block-boundary passes, whose normed row has a second reader, and the 4 MXFP8 passes keep
the split pass.

The split kernel stays as on main. On G13 the driver compiles its combine adds in index order from a loop-carried
+0.0, a chunk's eight subgroup sums in the order 0, 1, 2, 3, 7, 4, 5, 6, and the last-workgroup apply's chunk
partials in ascending order. The epilogue and the recompute consumers replay that order (`gc-isa-excerpt.txt`,
part 2). The fold takes only the lanes-8 two-rows-per-lane nvfp4 gather, the default on G13C and G13D, so other parts
keep their kernels: every shader that main builds compiles to the same SPIR-V with this change (`spv-same.sh`,
`spv-same.log`).

The driver folds a literal +0.0 start of a `precise` sum away. The first head of this change (5935450f) wrote both
epilogue sums from a literal +0.0, and the driver compiled the combine as p0 + p1 and the conv as s0 * w0
(`gc-isa-excerpt.txt`, part 1). Those differ from the split kernel when every term is -0.0, because +0.0 + -0.0 is
+0.0. 527587bb starts both sums from `params.beta`, which the host sets to +0.0, and the driver keeps that add. The
doctest "eager expert output GEMM fold replays or declines off its contract" now sets every routing weight to zero
and compares the outputs bit for bit, signed zeros included.

Arms in one venv with 527587bb's release wheel `mlx_omarchy-0.32.4.dev202612110819+527587b` (built on the 13-inch M1),
mlx-lm 0.32.0 and 527587bb's patch series (`gcb-apply.log`): f is the default; o sets
`MLX_OMARCHY_INKLING_GATHER_CONVRES=0`, which keeps the gather and the split pass. 527587bb also wrote the split
kernel's sums `precise` in the order above and started the o_proj conv-norm epilogue from #2130 at `params.beta`.
The final head drops both. The pinned split kernel compiled to the same float operations as main's, apart from two
and three fadd operand swaps (part 2), and the o_proj epilogue runs the same way in both arms.

## Results

`gcb-ab.sh` phase 1 (`gcb-ab1.log`) and phase 2 (`gcb-ab2r.log`):

- Waves per decode token (`gcb-waves-f.log`, `gcb-waves-o.log`): f 576, o 613. Dispatches: f 881, o 918. Per token,
  f runs `GatherQmmNvfp4L8S8R2ConvResEpiBF16` 37 times and the split pass 11 times; o runs the split pass 48 times.
- f against o along mlx-lm's prefill split, in one process, for the three decode prompts, the last prompt token and
  64 decode steps each (`probe_flag3.py`, `gcb-flag3.log`): 0 of 65 logits steps differ on every prompt.
- Decode, one process per arm, 3 prompts x 3 rounds x 64 tokens, the die cooled to 80 C before each process, in the
  order f, o, o, f, f, o, o, f (`gcb-i-1-f.log` to `gcb-i-8-f.log`), then o, f, f, o, o, f, f, o (`gcb-i-9-o.log` to
  `gcb-i-16-o.log`). Process medians in ms per token, in run order (`ab_stats.py f o gcb-i-*.log`):

| Prompt | f | o |
|---|---|---|
| chat | 17.792, 17.822, 17.830, 17.841, 17.711, 17.713, 17.814, 17.826 | 18.091, 18.079, 18.076, 18.163, 17.996, 18.479, 17.969, 18.073 |
| code | 17.789, 17.823, 17.885, 17.823, 17.706, 17.698, 17.818, 17.821 | 18.088, 18.069, 18.073, 18.364, 17.947, 20.959, 17.959, 18.076 |
| eng | 17.815, 17.818, 17.852, 17.900, 17.821, 17.771, 17.823, 17.857 | 18.096, 18.076, 18.130, 18.776, 17.968, 18.928, 17.955, 18.087 |

| Prompt | f median (8) | o median (8) | f / o | 95% bootstrap interval |
|---|---|---|---|---|
| chat | 17.818 | 18.078 | 0.9856 | 0.9796 to 0.9887 |
| code | 17.820 | 18.075 | 0.9859 | 0.9703 to 0.9909 |
| eng | 17.822 | 18.091 | 0.9851 | 0.9509 to 0.9917 |

The fold makes decode 0.26 to 0.27 ms per token faster, 1.4% to 1.5%. All 16 processes gave one token digest per
prompt (`check_digests.py --across`), and the device reopened after each phase.

The first phase 2 (`gcb-ab2-load.log`) ran beside other work on the host: the load average reached 8.4, and f
processes 14 and 15 started at a 104 C and a 111 C die after the 240 s cooling limit. Phase 2 ran again with the
whole host held (`gcb-ab2r.log`). In that run, o process 12 started at a 95.6 C die after the cooling limit, and the
load average reached 7.2 by process 13; its medians are the highest of arm o.

Op tests on the 13-inch (`gc-test.sh`, `gc-test2.log`): "eager expert output GEMM folds the post-mlp combine conv-res
split" passed in five processes with fresh random inputs (105,248 assertions each). It folds 2304 and 2112 channels
with one and three queries, with and without the depth-attention RMSNorm, after the split pass with a separate
NormApply and after the last-workgroup apply. "eager expert output GEMM fold replays or declines off its contract"
and the MoE combine, NormApply and o_proj fold cases passed. In the whole suite (`gc-fc-all.log`) 107 of 118 cases
passed. The 11 that failed are the ones #2130 lists: an RMSNorm buffer-reuse case, four broadcast cases and six
online-rope SDPA cases. None of them runs a kernel this change touches.

## Files

- `gcb-ab.sh`, `gcb-ab1.log`, `gcb-ab2r.log`, `gcb-apply.log`, `gcb-waves-f.log`, `gcb-waves-o.log`,
  `gcb-flag3.log`, `gcb-i-*.log`: the 16-inch run, with the venv and tree it builds.
- `gcb-ab2-load.log`: the first phase 2, beside other work on the host.
- `gc-test.sh`, `gc-test2.log`, `gc-fc-all.log`: the 13-inch op tests and the suite.
- `gc-isa-excerpt.txt`, `nir_ops.py`: the epilogue as the driver compiled it at 5935450f and 527587bb, and the split
  kernels at main against 527587bb.
- `spv-same.sh`, `spv-same.log`: the SPIR-V of the lanes kernels that main builds, from main and from this change.
- The probes the runs call and the statistics are the copies in `../2026-12-11-inkling-oproj-convres/`:
  `probe_flag3.py` (sha256 24585207...), `wave_count.py` (fadf03c2...), `decode_steady.py` (38c3a99a...),
  `check_digests.py` (56d23246...) and `ab_stats.py` (64a56fd9...). `mlx_provenance.py` is `scripts/mlx_provenance.py`
  (dd92927b...).
