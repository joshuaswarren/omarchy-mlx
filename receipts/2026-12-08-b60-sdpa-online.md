# B60 (BMG G21) decode SDPA: single-dispatch online-softmax default to 3071 keys

2026-12-08. Lane w80. Verdict: **online-softmax is the measured BMG default
through 3071 keys** (PR branch `w80/b60-sdpa-online`).

## Environment

- Lab box (name withheld); kernel `7.3.0-2-20261110.1-lab-ARCH`
- Intel Arc Pro B60 (BMG G21), PCI 0001:05:00.0, ANV Mesa `26.3.1-arch1.3`,
  apiVersion 1.4.363, deviceID `0xe211`
- Isolation: `flock /tmp/b60-gpu.lock` per leg;
  `VK_ICD_FILENAMES=intel_icd.json` pins B60-only enumeration;
  `MLX_OMARCHY_FOREIGN_ICD=intel_icd.json`, `MLX_OMARCHY_ALLOW_NON_APPLE=1`
- Wheel: `mlx-0.32.4.dev202612072250+diag.9da1812` (=#1929 head: BMG QMM
  2x8w2 default), provenance-verified; route forced per leg with
  `MLX_OMARCHY_SDPA_ONLINE_MAX_KEYS` (env leg) vs unset (default leg)
- mlx-lm 0.32.0 with `scripts/apply-mlx-lm-patches.sh` applied
- Model: `Qwen3-4B-4bit` affine-g64, `model.safetensors` sha256
  `e240c0bdc0ebb0681bf0da0f98d9719fd6ebe269a3633f81542c13e81345651d`,
  `config.json` sha256
  `b5efdcf3b0035a3638e7228dad4d85f5c4a23f156eb7cdb0b44c8366a5d34d9b`,
  `tokenizer_config.json` sha256
  `253153d0738ceb4c668d2eff957714dd2bea0b56de772a9fdccd96cbf517e6a0`
- Workload: `scripts/profile_generate.py --max-tokens 128 --temp 0
  --seed 0 --markers <f>`, `MLX_DISABLE_COMPILE=1`, greedy decode,
  per-dispatch NDJSON via `MLX_OMARCHY_GPU_PROFILE`

## Crossover map (decode GPU busy, 128 tokens)

| ctx | default route | default busy | online busy | delta |
|-----|---------------|--------------|-------------|-------|
| ~400 | SdpaDecodeNativeBF16Hd128 | 4042.6/4075.1 ms | 2160.3/2153.1 ms | **-47%** |
| ~2000 | SplitP1/P2 | 2510.9 ms | 2261.6 ms | **-10.0%** |
| ~3000 | SplitP1/P2 | 2465.6 ms | 2436.9 ms | -1.2% |
| ~4000 | SplitP1/P2 | 2346.9 ms | 2355.0 ms | +0.3% parity |
| ~8000 | SplitP1/P2 | 2476.7 ms | 2538.5 ms | +2.5% loss |

- The native route's 185us `SdpaDecodeNativeBF16Hd128` (6x the online
  kernel's 29us) drags the whole decode window ~2x; the <512 band is the
  largest win.
- Median inter-token ms tracks the same direction at every ctx.
- Online route dispatches `SdpaDecodeOnlineSg32BF16Hd128` (42164
  dispatches/token-tape vs split's 46736).

## Numerics (not bit-exact — disclosed)

5-prompt probe (ctx 322-502), 65 decode-step fp32 logit dumps, online vs
split/native default:

- max|dlogit| = 1.41, mean KL(p_default || p_online) = 3.05e-4
- **0/325 argmax flips**; greedy token ids identical on all 5 prompts
  in the probe window
- Full-generation greedy (128 tokens, 5 ctx points): identical at
  ctx~3000; the other 4 diverge at a single borderline token
  (chars 179-506 of ~600) then resample downstream — coherent output
  both sides; reduction-order divergence, not corruption
- Contrast: the *fused* online-rope kernel
  (`SdpaDecodeOnlineRopeSg32BF16Hd128`) is genuinely defective on BMG —
  see receipts/2026-12-08-b60-sdpa-online-rope-corruption.md. That defect
  does NOT touch this route: the plain online kernel stores no KV.

## Commands

```
flock /tmp/b60-gpu.lock env \
  VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/intel_icd.json \
  MLX_OMARCHY_FOREIGN_ICD=intel_icd.json MLX_OMARCHY_ALLOW_NON_APPLE=1 \
  MLX_DISABLE_COMPILE=1 \
  MLX_OMARCHY_GPU_PROFILE=<leg>.jsonl \
  python scripts/profile_generate.py \
    --model /home/joshuawarren/models/Qwen3-4B-4bit \
    --prompt "$(cat <prompt>)" --max-tokens 128 --temp 0 --seed 0 \
    --markers <leg>.markers.jsonl
python scripts/profile_analyze.py <leg>.jsonl --markers <leg>.markers.jsonl
```

Online legs add `MLX_OMARCHY_SDPA_ONLINE_MAX_KEYS=8448|99999`.
Raw legs: `~/scratch/w80-b60-runs/{s-def,s-def2,s-onl,s-onl2,def-1,online-1,k3-def,k3-onl,k4-def,k4-onl,k8-def,k8-onl}.jsonl`
on the bench host.
