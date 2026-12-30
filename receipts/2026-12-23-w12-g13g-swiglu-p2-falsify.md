# G13G: SwiGLU QMM_W2_PIPE twins falsified on the 13-inch M1

Lab host: jwm1-linux (13-inch M1, T8103), kernel `7.3.0-6-1-ARCH`.
GPU = `Apple M1 (G13G B1)`, Asahi Vulkan ICD
`/usr/share/vulkan/icd.d/aurora_icd.aarch64.json`, mesa-aurora
`1:26.3.0_devel` (aurora build).
mlx build: installed wheel `0.33.0.dev202612201000+a0387ca`
(`scripts/mlx_provenance.py`: `verified=match`). Harness scripts @
`71db8e8a`. Models `~/models/Qwen3-4B-4bit` (hidden 2560, SwiGLU
N=9728 = 8*1216) and `~/models/Qwen3-0.6B-4bit` (SwiGLU N=3072).

## Prior state

`qmm_swiglu_r2s19_p2_want` and `qmm_swiglu_r2s32_p2_want` are env-opt-in
only on G13G: the G13C ABBA measured resnorm-P2 -7.5% and swiglu-P2
neutral on the low-register serial tiles, so only RADV GFX1201 takes
the R2S32 twin by default (receipts/2026-12-16-vibe-rx9070-swiglu-r2s32-p2.md).
G13G's P2 arms were never measured — the Dec-12 wall sweep probed the
2B (N=6144), which fails every shape gate the P2 twins sit behind.

## Engagement (dispatch census)

`MLX_OMARCHY_TRACE_DISPATCH=1`, 8-token decode:

- `MLX_OMARCHY_SWIGLU_R2S19_P2=1` on Qwen3-4B: kernel 835
  (`QmmVecQ4SwigluBF16R2S19W2Fast`) -> 1506
  (`QmmVecQ4SwigluBF16R2S19W2FastP2`) x504 dispatches — the whole
  MLP up/down path.
- `MLX_OMARCHY_SWIGLU_R2S32_P2=1` on Qwen3-0.6B: kernel 1409 ->
  1657 x392 dispatches.
- Every other kernel id/grid unchanged in both arms.

## Bit-exactness

P2 twins are 0-ULP bit-identical to the serial tiles by construction
(identical geometry and fma order; only load issue timing moves —
`device.h` "Pure." markers). Measured: identical greedy
`ids_sha256_16` `b22272cc6c4d3abf` (4B) and `72109a808ea71e26` (0.6B)
on every leg (48 decode tokens + 16 warmup each, EOS suppressed,
prompt "What is the capital of France?", temp 0,
`MLX_DISABLE_COMPILE=1`, idle-guard ticket serialization).

## ABBA (same binary, env =1 vs unset, interleaved pairs)

Qwen3-4B `SWIGLU_R2S19_P2` — 20 interleaved pairs:

| pair | unset | =1 |
|---|---|---|
| 0 | 23.26 | 23.52 |
| 1 | 23.03 | 23.02 |
| 2 | 23.47 | 23.23 |
| 3 | 23.39 | 22.73 |
| 4 | 23.59 | 22.83 |
| 5 | 23.61 | 23.43 |
| 6 | 23.20 | 23.13 |
| 7 | 23.18 | 22.84 |
| 8 | 23.54 | 23.21 |
| 9 | 23.04 | 23.48 |
| 10 | 22.44 | 21.92 |
| 11 | 23.08 | 22.89 |
| 12 | 21.86 | 22.64 |
| 13 | 23.31 | 22.23 |
| 14 | 23.07 | 23.13 |
| 15 | 22.76 | 22.81 |
| 16 | 22.63 | 22.62 |
| 17 | 22.79 | 21.87 |
| 18 | 23.31 | 21.95 |
| 19 | 23.00 | 22.90 |
| med | 23.130 | 22.862 (**-1.16%**) |

=1 wins 5/20 pairs (2/10 in the first chunk, 3/10 in the second —
direction consistent across chunks). Greedy ids identical on every leg.

Qwen3-0.6B `SWIGLU_R2S32_P2` — pairs 0-9:

| pair | unset | =1 |
|---|---|---|
| 0 | 123.86 | 96.41 |
| 1 | 123.81 | 96.82 |
| 2 | 127.50 | 93.01 |
| 3 | 127.18 | 98.79 |
| 4 | 118.55 | 97.28 |
| 5 | 122.53 | 92.63 |
| 6 | 119.21 | 94.31 |
| 7 | 122.68 | 97.56 |
| 8 | 127.15 | 96.76 |
| 9 | 122.94 | 96.12 |
| med | 123.374 | 96.586 (**-21.7%**) |

=1 wins 0/10 pairs — the 1024-lane R2S32 twin pays its double-buffered
weight/scale/bias/x load latency outright on the 8-core part, the
opposite of the RX 9070 measurement (+2.0% decode).

## Verdict

No device-gate change: G13G keeps the serial tiles. The env opt-ins
stay live for future parts; the G13G row joins the G13C falsification
in the `device.h` comments so the next sweep skips these arms.

## Command

```
env [MLX_OMARCHY_SWIGLU_R2S19_P2=1] \
  VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/aurora_icd.aarch64.json \
  HF_HUB_OFFLINE=1 MLX_DISABLE_COMPILE=1 \
  ~/.local/share/coreglass/venv-main/bin/python scripts/bench_decode.py \
  --model ~/models/Qwen3-4B-4bit \
  --prompt "What is the capital of France?" --tokens 48 --warmup-tokens 16
```

Logs: `~/scratch/w12-prof/abba-SWIGLU_R2S19_P2-4b/`,
`~/scratch/w12-prof/abba-SWIGLU_R2S32_P2-06/` on jwm1. Fresh process
on every leg under idle-guard `gpu-turn` serialization.
