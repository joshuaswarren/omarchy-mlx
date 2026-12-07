# Digit clips on a 16-inch M1 Max, 2026-12-07

The installed dictation path scored **23/30** on the 30 narrowband digit clips.

The card baseline was 15/30. The banked run on this machine on 2026-11-22 was 17/30. The V1 pull request, omarchy-mlx #1145, merged at `c764d9011fe6c28fb834562339df6efef9ea68de` and reported 19/30 on an earlier host. This run is 23/30.

The path uses the ANE encoder and the MLX GPU for mel and decode. There is no separate GPU-encoder switch in this build.

The seven misses:

| Clip | Want | Got |
|---|---|---|
| 0_george_0.wav | zero | (empty) |
| 0_nicolas_0.wav | zero | vie |
| 3_nicolas_0.wav | three | yeah |
| 4_nicolas_0.wav | four | yeah |
| 5_nicolas_0.wav | five | i |
| 6_nicolas_0.wav | six | see |
| 8_nicolas_0.wav | eight | hey |

`3_george_0` and `6_jackson_0`, the two clips V1 named, are not in the miss list.

`score.json` is the per-clip log.
