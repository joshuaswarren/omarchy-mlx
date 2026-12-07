# Digit clips on a 16-inch M1 Max, 2026-12-07

The installed dictation path scored **23/30** on the 30 narrowband digit clips. A second run with dispatch tracing scored **23/30** again.

The card baseline was 15/30. The banked run on this machine on 2026-11-22 was 17/30. omarchy-mlx #1145 merged at `c764d9011fe6c28fb834562339df6efef9ea68de`. This run's build is `mlx 0.32.4.dev202612010628+a87af56e5`, not that merge.

The path uses the ANE encoder and the MLX GPU for mel and decode.

| Field | Value |
|---|---|
| Source commit | `a87af56e5` |
| Kernel | `7.3.0-2-20261110.1-lab-ARCH` |
| Boot | `ed6fa379-b992-4417-8b16-7549015fd413` |
| Mesa | `a47a8a6766` |
| Vulkan device | `apple,agx-g13c` Honeykrisp, ICD API 1.4.363 |
| ANE driver | `0.5.7-main.1`, srcversion `1BE1B4BCF1D016C1528A131` |
| ANE compiler | `hwxv2-to-anec 6a963f975ae191b1b303ddf3cb5234c9e49ad837` |
| Encoder program | `13c744231524d440b0a774155343df9ade0bbcbc37edc4b1ccf9698e580d5453` |
| Model | [mweinbach1/parakeet-tdt-0.6b-v3-coreml](https://huggingface.co/mweinbach1/parakeet-tdt-0.6b-v3-coreml) snapshot `b650695c2322ee5281dff48d7345b2f3a58ff018` |
| Command | `MLX_OMARCHY_TRACE_DISPATCH=1 /usr/lib/omarchy-mlx/venv/bin/python3 /home/joshuawarren/scratch/w7b-v08-score.py` |
| Dispatches | 14949, no recovery enter, GPU timeout delta 0 |
| Result | 23/30 |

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

`3_george_0` and `6_jackson_0` are not in the miss list.

`score.json` is the per-clip log. `provenance.json` is the hardware identity and the dispatch summary.
