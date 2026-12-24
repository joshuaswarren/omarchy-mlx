# G13G: SDPA_ONLINE_MAX_KEYS 2304 cap held from above (4B, 4261 keys)

Lab host: jwm1-linux (13-inch M1, T8103), kernel `7.3.0-6-1-ARCH`.
GPU = `Apple M1 (G13G B1)`, Asahi Vulkan ICD
`/usr/share/vulkan/icd.d/aurora_icd.aarch64.json`, mesa-aurora
`1:26.3.0_devel` (aurora build). mlx build: installed wheel
`0.33.0.dev202612201000+a0387ca` (`scripts/mlx_provenance.py`:
`verified=match`). Harness scripts @ `71db8e8a`. Model
`~/models/Qwen3-4B-4bit` (HD=128).

## Prior state

`sdpa_online_max_keys` defaults G13G (HD=128) to 2304 keys: the
one-dispatch online-softmax route covers ctx <= 2048 + generation
headroom, and deeper contexts fall back to the shipped split-K path.
G18G/G14C stream the same kernel through 8K (cap 8448), so the G13G
2304 cap could have been an untested leftover rather than a measured
crossover — the G13G wins were only measured through ctx 2048
(+2.68%), never from above.

## Method

ABBA at a 4261-key prompt (`~/scratch/w12-prof/prompt-3k.txt`,
4261 prompt tokens): A legs `MLX_OMARCHY_SDPA_ONLINE_MAX_KEYS=2304`
(shipped default; split-K at this depth), B legs `=8448` (forces
one-dispatch online-softmax at 4261 keys). 8 interleaved pairs,
32 decode tokens + 8 warmup per leg, temp 0,
`MLX_DISABLE_COMPILE=1`, fresh process per leg under idle-guard
`gpu-turn` serialization.

## ABBA

| pair | 2304 | 8448 |
|---|---|---|
| 0 | 18.274 | 17.489 |
| 1 | 18.355 | 17.757 |
| 2 | 17.734 | 17.378 |
| 3 | 17.745 | 18.116 |
| 4 | 18.137 | 17.788 |
| 5 | 18.171 | 18.419 |
| 6 | 18.138 | 17.069 |
| 7 | 17.689 | 18.303 |
| med | 18.138 | 17.773 (**-2.01%**) |

B wins 3/8 pairs. Greedy `ids_sha256_16` `ea9194cc8b65ffe9` identical
on all 16 legs — the forced-online route is bit-exact, just slower.

## Verdict

No device-gate change. The forced-online route shows no gain at
4261 keys: the cap wins 5 of 8 pairs (chance alone gives that or
better in 36 of 100 cases), the pair median is -1.97%, and single
pairs run from -5.9% to +3.5%. The 2304 cap therefore stays, but
eight pairs with this spread do not settle whether the cap is
optimal — only that this direction showed no win at this depth.
The likely cause (unverified) is that the redundant KV re-reads of
the single-dispatch route overtake its dispatch savings on the
8-core part; G13C documented the same crossover shape at ctx 4096
(-7.25%). The G13G comment in `device.h` records the upper
measurement.

## Command

```
env MLX_OMARCHY_SDPA_ONLINE_MAX_KEYS=[2304|8448] \
  VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/aurora_icd.aarch64.json \
  HF_HUB_OFFLINE=1 MLX_DISABLE_COMPILE=1 \
  ~/.local/share/coreglass/venv-main/bin/python scripts/bench_decode.py \
  --model ~/models/Qwen3-4B-4bit \
  --prompt "$(cat ~/scratch/w12-prof/prompt-3k.txt)" \
  --tokens 32 --warmup-tokens 8
```

Logs: `~/scratch/w12-prof/abba-deep-sdpa-online/` on jwm1
(`dleg{0-7}{a,b}.log`, `p0.json`).
