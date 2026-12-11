# Inkling-2 decode: the conv-res epilogue gather loads its next x words one iteration ahead, 0.4-0.6% faster

Date: 2026-12-11. Decode: 16-inch M1 Max MacBook Pro (G13C), kernel `7.3.0-6-2-egpu-ARCH` (`linux-aurora
7.3.0.aurora6-1`), Vulkan driver `vulkan-aurora 1:26.3.0_devel.20261207.236187.ea19aab59df4-3` (Borealis). Model:
`mlx-community/Inkling-2-Mini-4bit`.

## Change

`GatherQmmNvfp4L8S8R2ConvResEpiBF16` (#2141) runs the expert output GEMM of 37 nvfp4 MoE passes per decode token,
with the combine and the conv-res split pass as an epilogue. One workgroup takes 8 channels, and its subgroup s
computes index row s. The plain lanes kernel gives a workgroup 64 channels of one index row, so its 8 subgroups read
one x row and 7 of them find it in the cache. In the fused kernel the 8 subgroups read 8 different x rows, and the
loop loads x at the head of each iteration and uses it at once.

In a dispatch-mode profile of decode (diagnostic build of #2141 at 527587bb, `gq_split.py`, `gq-split.log`), the
fused kernel took 67.6 us (median per dispatch, including the barrier before it) where the plain output GEMM it
replaces took 62.1 us with the fold off.

The CMB_CONVRES variant now loads the next iteration's x words before the current iteration's math, as the kernel
already does for the weight and scale words. The last iteration reloads its own words. The values and the math do
not change, and the three plain variants compile to the same SPIR-V as main (`spv-same.log`, made with
`../2026-12-11-inkling-gather-convres/spv-same.sh`).

## Results

`gx-ab.sh` phase 1 (`gx-ab1.log`) and phase 2 (`gx-ab2.log`). Arms: p is #2141's head 30ccebd3
(`mlx_omarchy-0.32.4.dev202612111043+30ccebd`), e is this change on it, c3a3f903
(`mlx_omarchy-0.32.4.dev202612111210+c3a3f90`). Each venv verified against its own wheel's RECORD. This branch's
commit is c3a3f903 cherry-picked onto main.

- Waves per decode token (`gx-waves-*.log`): p 574, e 574, and 611 with the fold off. Dispatches: 879, 879, 916.
- e against the fold off (e's venv with `MLX_OMARCHY_INKLING_GATHER_CONVRES=0`) along mlx-lm's prefill split, one
  process, 3 prompts, the last prompt token and 64 decode steps each (`probe_flag3.py`, `gx-flag3.log`): 0 of 65
  logits steps differ.
- Decode, one process per arm, 3 prompts x 3 rounds x 64 tokens, the die cooled to 80 C before each process, in the
  order p, e, e, p, p, e, e, p (`gx-i-1-p.log` to `gx-i-8-p.log`), then e, p, p, e, e, p, p, e (`gx-i-9-e.log` to
  `gx-i-16-e.log`). All 16 gave one token digest per prompt. Process medians in ms per token, in run order:

| Prompt | p | e |
|---|---|---|
| chat | 17.885, 17.804, 17.989, 17.728, 17.825, 17.867, 17.932, 17.806 | 17.844, 17.791, 17.890, 17.720, 17.668, 17.745, 17.671, 17.852 |
| code | 17.905, 17.880, 17.950, 17.752, 17.890, 17.879, 17.796, 17.811 | 17.818, 17.797, 17.927, 17.742, 17.677, 17.740, 17.681, 17.853 |
| eng | 17.917, 17.819, 17.930, 17.758, 17.853, 17.849, 17.846, 17.889 | 17.832, 17.791, 17.889, 17.773, 17.671, 17.704, 17.722, 17.912 |

| Prompt | p median (8) | e median (8) | p / e | 95% bootstrap interval |
|---|---|---|---|---|
| chat | 17.846 | 17.768 | 1.0044 | 0.9980 to 1.0108 |
| code | 17.880 | 17.770 | 1.0062 | 0.9994 to 1.0105 |
| eng | 17.851 | 17.782 | 1.0039 | 0.9986 to 1.0094 |

The change makes decode 0.07 to 0.11 ms per token faster, 0.4% to 0.6%, about 2 to 3 us per fused dispatch. The host
load average reached 5.4 before process 3 (e) and 5.9 before process 15 (p).

## Files

- `gx-ab.sh`, `gx-ab1.log`, `gx-ab2.log`, `gx-apply.log`, `gx-waves-*.log`, `gx-flag3.log`, `gx-i-*.log`: the
  16-inch run.
- `gq_split.py`, `gq-split.log`: the per-shape split of the dispatch-mode profile.
- `spv-same.log`: the SPIR-V of the lanes kernels that main builds, from main and from this change.
- The probes the run calls and the statistics are the copies in `../2026-12-11-inkling-oproj-convres/`:
  `probe_flag3.py` (sha256 24585207...), `wave_count.py` (fadf03c2...), `decode_steady.py` (38c3a99a...),
  `check_digests.py` (56d23246...) and `ab_stats.py` (64a56fd9...). `mlx_provenance.py` is `scripts/mlx_provenance.py`
  (dd92927b...).
