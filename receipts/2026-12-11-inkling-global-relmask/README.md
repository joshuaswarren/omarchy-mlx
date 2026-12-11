# Inkling-2 full-attention decode masks the raw rel head: 8 fewer waves per token, bit-identical

Date: 2026-12-11. Machine: 16-inch M1 Max MacBook Pro (G13C), kernel `7.3.0-6-2-egpu-ARCH` (`linux-aurora
7.3.0.aurora6-1`), firmware OS 13.5, system firmware 26.6.2, m1n1 1.0.0b18-g3f0fcc9d, Vulkan driver `vulkan-aurora
1:26.3.0_devel.20261207.236187.ea19aab59df4-3` (Borealis, API 1.4.363). Model: `mlx-community/Inkling-2-Mini-4bit`.

## Change

On each of the 8 full-attention layers of an Inkling-2-Mini decode token, attention ran as a chain: the Q/K/V/rel
head norm (`InklingQkvrNormSg32BF16`), then the rel-logits mask (`InklingRelLogitsMask2DBF16`) on the normalized rel
head, then the SDPA. The mask waited one wave for the head norm.

`mlx-lm-inkling2-global-relmask-norm.patch` keeps the raw rel head for the mask when the head norm's tau is `None` or
a Python float. The mask then runs `InklingRelLogitsMask2DNormBF16`, which applies the rel head's ScaledL2Clip and
that tau itself. The head norm still runs for q, k and v. The mask no longer waits for it. There is no MLX change.

Both arms ran main's release wheel `mlx_omarchy-0.32.4.dev202612110027+4afd474` (`752afcc765a4f13d`, built on the
13-inch M1) in one venv with mlx-lm 0.32.0 and the patch series of 8838ad24 (`cg-apply.log`). g is the default; o
sets `MLX_OMARCHY_INKLING_GLOBAL_RELMASK_NORM=0`, which keeps main's chain.

## Results

`gr-ab.sh`, `gr-ab.log`:

- Waves per decode token (`gr-waves-g.log`, `gr-waves-o.log`): g 661, o 669; 966 dispatches on both. Per token, g
  runs `InklingRelLogitsMask2DNormBF16` 8 times and o runs `InklingRelLogitsMask2DBF16` 8 times.
- g against o along mlx-lm's prefill split, in one process, for the three decode prompts, the last prompt token and
  64 decode steps each (`probe_flag3.py`, `gr-flag3.log`): 0 of 65 logits steps differ on every prompt.
- Decode, one process per arm, 3 prompts x 3 rounds x 64 tokens, the die cooled to 80 C before each process. Two
  runs in the order g, o, o, g, g, o, o, g: `gr-ab.sh` (`gr-i-*.log`) and `gr-ab2.sh` (`gr-ab2.log`,
  `gr2-i-*.log`). Process medians in ms per token, in run order:

| Run | Prompt | g | o | g / o (medians) |
|---|---|---|---|---|
| 1 | chat | 18.393, 18.186, 18.207, 18.427 | 18.366, 18.408, 18.862, 18.350 | 0.9953 |
| 1 | code | 18.389, 18.206, 18.233, 18.408 | 18.360, 18.391, 18.355, 18.271 | 0.9975 |
| 1 | eng | 18.385, 18.234, 18.252, 18.430 | 18.413, 18.423, 18.498, 18.297 | 0.9946 |
| 2 | chat | 18.331, 18.501, 18.397, 18.301 | 18.360, 18.225, 18.264, 18.240 | 1.0061 |
| 2 | code | 18.371, 18.945, 18.405, 18.241 | 18.344, 18.216, 18.238, 18.267 | 1.0074 |
| 2 | eng | 18.367, 21.459, 18.419, 18.242 | 18.395, 18.313, 18.368, 18.279 | 1.0029 |

Over the 16 processes:

| Prompt | g median (8) | o median (8) | g / o | 95% bootstrap interval |
|---|---|---|---|---|
| chat | 18.362 | 18.355 | 1.0004 | 0.9919 to 1.0079 |
| code | 18.380 | 18.308 | 1.0040 | 0.9939 to 1.0084 |
| eng | 18.376 | 18.381 | 0.9997 | 0.9915 to 1.0060 |

The decode A/B does not resolve the change. Each interval holds 1, and the runs disagree on the sign. In run 2 the
load average rose from 2.5 to 5.9 during the second g process (`gr-ab2.log`), and that process has the slowest value
of every prompt in the run. At the 4.3 us per wave that #2114 measured, 8 waves are worth about 34 us per token,
0.19%. That is below the resolution of this A/B. All 16 processes gave one token digest per prompt
(`check_digests.py --across`), and the device reopened after each run.

Past the log-scaling floor (`gr-long.sh`, `gr-long3.log`, same venv): `probe_long.py` compares g against o in one
process on a 12,289-token prompt in 128-token prefill chunks. The 32 chunks that end past n_floor 8192 get a tau
array, and the 17 decode steps after the prompt get a scalar tau of about 1.04. The logits of all 17 steps are
bit-equal, the caches are equal and the tokens are equal. In the second decode step, g runs the mask on the raw r
(`InklingRelLogitsMask2DNormBF16`) 48 times; o runs it 40 times and runs `InklingRelLogitsMask2DBF16` 8 times.

## Files

- `gr-ab.sh`, `gr-ab.log`, `cg-apply.log`, `gr-waves-g.log`, `gr-waves-o.log`, `gr-flag3.log`, `gr-i-*.log`: the
  first run, with the venv and tree it builds.
- `gr-ab2.sh`, `gr-ab2.log`, `gr2-i-*.log`: the second decode run in the same venv.
- `gr-long.sh`, `gr-long3.log`: the long-context run.
- `probe_flag3.py`, `probe_long.py`, `wave_count.py`, `decode_steady.py`, `check_digests.py`: the probes the runs
  call.
