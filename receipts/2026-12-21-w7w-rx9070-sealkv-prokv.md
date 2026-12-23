# jw14m2-linux RX 9070 — SealKV PRO-KV (pre-RoPE mean removal) — w7w

Clean-room PRO-KV (arXiv:2603.11090) on the landed SealKV cache
(arXiv:2612.02036), opt-in via `MLX_OMARCHY_SEALKV_PROKV=1`. One per-channel
pre-RoPE mean `c` is removed from keys as the rotated offset `o_j = R_j c`
before quantization and added back at decode; the fused Split-K decode kernel
takes the score correction `q . o` through its existing additive mask-bias
slot, so no new shader, op, or kernel is introduced. Zero code from
Shyanko/DefectQuant.

## Environment

- Host: jw14m2-linux (aarch64), `AMD Radeon RX 9070 (RADV GFX1201)`, radv,
  Vulkan apiVersion 1.4.363, mesa-aurora 1:26.3.0_devel.20261201.234660.a47a8a6766b-1,
  kernel 7.3.0-2-20261110.1-lab-ARCH
- Wheel (both arms): `mlx-omarchy 0.33.0.dev202612210406+1e405cf`
  (source commit 1e405cff4); provenance `verified=match`,
  core.cpython-314 sha256 b0d86a0579eb262c...
- mlx-lm pin: 0.31.4.dev132+g94cdcae13 (commit 94cdcae), series
  `patches/mlx-lm-0.32`
- Arms: `~/.venvs/w7w-prokv-base` (series, no prokv patch) vs
  `~/.venvs/w7w-prokv` (series + `mlx-lm-sealkv-prokv.patch`). Same wheel
  on both; the mlx-lm patch layer is the only delta.
- GPU lock: `/tmp/m2-gpu.lock` held for every run.

## 0-ULP default path

`tests/test_mlx_lm_sealkv_prokv.py` + cross-venv digest probe
(`/tmp/w7w_prokv_ulpparity.py`, same fixed inputs through
`SealedQuantizedKVCache(group_size=64, bits=4)`):

- `base` PROKV=0 vs PROKV=1: identical kq/vq/km/krec/vrec digests (env is inert
  without the patch).
- `cand` PROKV=0 == `base`: kq 97632b0b/d321078c/e91dec44,
  vq 570ddf3f/d5948e6e/2da2e88d, km 35e51e75, krec d2b94041, vrec c6a6a258 —
  identical digests. The default path is bit-identical.
- `cand` PROKV=1: k_c set; kq digests differ (PRO-KV encoding), vq digests
  identical (value path untouched — keys-only change).

## Quality parity (real model)

`/tmp/w7w_prokv_realkeys.py`: Qwen3-4B-Instruct-2507-4bit layer-0 post-RoPE
K (RoPE dims=128, traditional=False) on a 66-token prompt, sealed cache
reconstruction error vs exact keys:

| bits | BMS mean | PROKV mean | BMS max | PROKV max |
|------|----------|------------|---------|-----------|
| 4    | 0.31250  | 0.24512    | 4.8438  | 3.4688    |
| 8    | 0.03247  | 0.02637    | 0.4883  | 0.4453    |

PRO-KV cuts key reconstruction error ~21.6% at 4-bit and ~18.8% at 8-bit on
real keys. Fused decode vs dense reconstruction: max |diff| 0.00073
(mask-slot add-back).

Synthetic key parity (scripted child, mean |recon err|): PROKV 0.02283 vs
BMS 0.03613 (-37%); c-estimate |k_c - c_true| max 0.084 at bf16 on a 96-token
window.

Greedy token parity (generate_step x64, seed fixed, `seal-kv --kv-bits 4`,
Qwen3-4B): PROKV=0 vs PROKV=1 identical for 43/48 leading tokens; the 5
divergent tokens stay on-distribution (quant-tolerance level). Both arms are
deterministic across repeats.

## Matched ABBA decode (same wheel, cross-venv)

`mlx_lm generate --model mlx-community/Qwen3-4B-Instruct-2507-4bit
--seal-kv --kv-bits 4 --max-tokens 256 --temp 0 --seed 0`, order
base-cand-cand-base under the GPU lock:

| run | arm   | decode tok/s |
|-----|-------|--------------|
| 1   | base  | 85.279       |
| 2   | cand  | 85.274       |
| 3   | cand  | 85.393       |
| 4   | base  | 85.628       |

medians: base 85.45, cand 85.33 (-0.14%, within run noise). PRO-KV costs
one small matmul per sealed-block score buffer — no measurable decode delta
at 256 tokens; peak memory identical at 2.366 GB.

## LDS budget

PRO-KV adds no kernel: the landed SealKV seal shader holds ~1.1 KB shared
(s_mu + partials) and the decode P1 variant's shared use is unchanged —
the score correction arrives through the existing mask binding.
