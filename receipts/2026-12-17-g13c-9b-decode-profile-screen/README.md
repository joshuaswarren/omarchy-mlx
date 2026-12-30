# G13C (Apple M1 Max) Qwen3.8-9B-4bit decode: kernel profile and env-arm screen, 2026-12-17

Question: what is the #1 decode kernel cost on an M1 Max (G13C) for the 9B 4-bit model, and does any existing tile or geometry switch beat the current default by the +3.0% bar with identical ids? Answer: the two biggest kernels are the dense Q4 SwiGLU and ResNorm GEMVs (59% of decode GPU time), and every existing switch I could reach is within +-2% of the default or much worse. One switch, `MLX_OMARCHY_RESNORM_D4096_MIDSB=0`, is a real but small +0.86% (6/6 legs, identical ids): under the bar, so no default change. Receipts only.

## Profile (diagnostics wheel, per-dispatch timestamps)

Qwen3.8-9B-mlx-4Bit, a short raw prompt ("Write a short note about the sea."), 128 greedy tokens, `MLX_DISABLE_COMPILE=1`, `scripts/profile_generate.py` + `scripts/profile_analyze.py`. Full report: `profile-report.txt`.

Decode window: 127 inter-token intervals, 22.12 ms median interval, GPU busy 21.51 ms per token (97.2%), 165 dispatches and 1.0 submissions per token. The decode is GPU-paced; host work is not a lever.

| kernel | ms/token | share of GPU time |
|---|---:|---:|
| `QmmVecQ4ResNormVec4BF16R2S32W2FastD4096Midsb` (o_proj / down_proj + residual + RMSNorm, 63.5 per token, mean 104.5 us) | 6.63 | 29.6% |
| `QmmVecQ4SwigluBF16R2S16W2Fast` (gate+up+SwiGLU, 31.75 per token, mean 207.8 us) | 6.60 | 29.5% |
| `QmmVecQ4MultiSubgroupBF16R2S15W2UpfrontFast4M` (GDN 4-member projection) | 2.98 | 13.3% |
| `GatedDeltaDecodeConvNormBF16PfGqa` | 2.09 | 9.4% |
| `QmmVecQ4WordSubgroupBF16R2S32W2FastB1` (lm_head, 1 per token) | 1.81 | 8.1% |
| `QmmVecQ4MultiSubgroupBF16R2S16W2UpfrontFast3M` | 0.89 | 4.0% |
| everything else (SDPA, norms, sampling) | about 1.0 | about 6% |

These are the same two kernels the G13C receipts of 2026-12-10 to 12-13 already tuned (R2S16 at N % 1024 == 0, `receipts/2026-12-13-g13c-swiglu-r2s19-over-r1`; ResNorm D=4096 Midsb, `receipts/2026-11-27-g13c-sw-upfront-rn-midsb.md`). This receipt only checks that those choices still hold on the 9B model with the current Honeykrisp build.

## Env-arm screen (release wheel, one fresh process per leg, arms rotated each round, 1 warm-up discarded)

128-token prompt, 128 greedy tokens, 3 legs per arm. `ids_sha256_16` is `e753eb238f7cd8bc` on all 15 legs.

| arm (env) | decode tok/s median | vs default | what it selects |
|---|---:|---:|---|
| default | 57.672 | | Swiglu R2S16W2Fast, ResNorm D4096 Midsb |
| `MLX_OMARCHY_RESNORM_D4096_MIDSB=0` | 58.100 | +0.74% | ResNorm D4096 with the UPFRONT load (not Midsb) |
| `MLX_OMARCHY_RESNORM_D4096_P2=1` | 57.480 | -0.33% | pipelined-load ResNorm D4096 (default on RADV GFX1201) |
| `SWIGLU_R2S16=0 SWIGLU_R1=0 SWIGLU_R2S32=1` | 56.621 | -1.82% | SwiGLU R2S32W2Fast (1024-lane, 64 cols/WG, 192 WGs) |
| same + `SWIGLU_R2S32_P2=1` | 26.292 | -54.41% | double-buffered SwiGLU R2S32: a register cliff on G13C |

The arm field written by `bw_leg.py` (`"arm": "unset"`) refers to `MLX_OMARCHY_BATCH_WORK` and is not the screen arm; the screen arm is `arm_name` in `screen-legs.jsonl`.

## Strict ABBA on the one candidate

1 warm-up + (B A A B) x 3 = 12 legs, B = default, A = `MLX_OMARCHY_RESNORM_D4096_MIDSB=0`. Raw: `abba-legs.jsonl`.

| arm | legs (tok/s) | median |
|---|---|---:|
| B default | 57.605, 57.532, 57.597, 57.585, 57.464, 57.666 | 57.591 |
| A MIDSB=0 | 57.889, 58.105, 58.133, 58.044, 58.102, 58.072 | 58.087 |

Median delta +0.86%; per BAAB block +0.74%, +0.86%, +0.91% (3/3). Every A leg is above every B leg. `ids_sha256_16` `e753eb238f7cd8bc` on all 12 legs (the kernels differ only in how scale/bias are loaded; fma order is unchanged, so the result is 0-ULP by construction, and the 12 legs agree at the token level). Prefill (128-token prompt, same legs) 219.3 vs 219.4 tok/s, no change.

## Conclusion

No arm clears +3.0%. The MIDSB result may reflect the comment on that switch (Midsb was chosen to win on two specific Mesa builds; this host runs a different Borealis build). That is a hypothesis; I did not test other Mesa builds. A default change for +0.86% would be unsupported by this bar and was only measured on one model, one context, one board. The remaining lever on this board is bandwidth in the SwiGLU and ResNorm GEMVs themselves, which needs a new kernel, not a switch.

## Setup

| Item | Value |
|---|---|
| Board | Apple M1 Max (G13C C0), Honeykrisp-derived Borealis (Mesa 26.3.0-devel), Linux 7.3.0-6-2 egpu kernel; the host also carries other GPUs, MLX selected the Apple device (`profile-report.txt` line 2) |
| Wheels | decode legs: `mlx_omarchy-0.32.4.dev202612170429+9fe37e0c0` (sha256 `121c3d858a222706b42e805808974c830c4b10003c69fa85af9abb4d814a5459`); profile: `0.32.4.dev202612170328+diag.b17bef9` (sha256 `a73653d1503b1d51b840a5f4100e3f343f8d6ab6103f26d552c38abae92e1c93`); mlx-lm 0.32.2 |
| Model | Qwen3.8-9B-mlx-4Bit, `model.safetensors` sha256 `b2c47ca5681b0e641852e5ca2ea5a5fb87d82d6329de7469d3cd42c3ad03ea15` |
| Run | one fresh process per leg, exclusive host GPU lock per leg, `MLX_DISABLE_COMPILE=1`, no `VK_*` pinning |
| Scripts | `bw_leg.py` (leg), `screen.sh`, `abba.sh` (paths parameterised) |

## Limits

3 legs per arm in the screen and 6 per arm in the ABBA; the default arm's own spread is about 0.2%, so the +0.86% is resolved but small. One model, one 128-token context. The 2B/4B/Inkling models and long context were not run. No new kernel was written.
