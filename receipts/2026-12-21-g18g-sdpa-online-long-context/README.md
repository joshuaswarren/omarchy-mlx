# G18G (Apple M6): one-dispatch decode SDPA through 8448 keys, +5.4% to +8.6% decode past 2304 keys

Date: 2026-12-21. Author-Model: anthropic/claude-opus-5-6

## Change

`sdpa_online_max_keys` and `sdpa_online_rope_max_keys` go from 2304 to 8448 keys for G18G at head width 128.
G18G received the 2304 value from the G13C table together with the rest of the fast-decode gate set
(`receipts/2026-11-29-g18g-fastdecode`), with no length sweep. Past 2304 cached keys, decode left the fused
one-dispatch kernel (`SdpaDecodeOnlineRopeSg32BF16Hd128G13CB4`) for the two-pass split-K pair. No shader changes.
8448 is the G14C bound: 8K of context plus 256 generated tokens.

## Result: release wheels, default routes, no route variables set

Median decode ms per token. A = main `4cbc1ec669`, B = this change `fd2269b486`.

| Model | Context | A ms (range) | B ms (range) | A tok/s | B tok/s | Decode | Legs A/B | Greedy ids |
|---|---:|---|---|---:|---:|---:|---|---|
| Qwen3-4B 4-bit | 512 (control) | 25.73 (24.78-25.75) | 25.27 (24.76-28.83) | 38.87 | 39.58 | +1.8% | 10/9 | same |
| Qwen3-4B 4-bit | 2560 | 29.89 (29.53-30.49) | 27.53 (27.01-28.27) | 33.45 | 36.33 | **+8.6%** | 10/10 | same |
| Qwen3-4B 4-bit | 4096 | 31.31 (31.18-32.28) | 29.52 (28.79-30.48) | 31.93 | 33.87 | **+6.1%** | 10/10 | same |
| Qwen3-4B 4-bit | 8192 | 36.77 (35.75-39.99) | 34.26 (33.48-34.44) | 27.19 | 29.19 | **+7.3%** | 10/10 | same |
| Qwen3-8B 4-bit | 2560 | 44.78 (43.53-45.00) | 42.00 (41.20-42.27) | 22.33 | 23.81 | **+6.6%** | 5/5 | same |
| Qwen3-8B 4-bit | 4096 | 45.97 (45.52-52.73) | 43.63 (42.99-43.97) | 21.75 | 22.92 | **+5.4%** | 6/6 | same |
| Qwen3-8B 4-bit | 8192 | 50.95 (50.15-51.74) | 47.59 (47.47-48.26) | 19.63 | 21.01 | **+7.1%** | 6/6 | same |

- Every row past 2304 keys is disjoint: the slowest B leg beats the fastest A leg.
- Both wheels run the same kernel at 512 keys, so the control's +1.8% is the noise floor of this comparison.
- Prefill does not use this route and is unchanged.
- Three legs are missing from the logs (1 of 80 on 4B, 2 of 36 on 8B): the lab's job wrapper wrote its closing
  lines over them. They are excluded, not reconstructed.

## Profile before the change

Diagnostics wheel of main, Qwen3-4B, route selected with the two `_MAX_KEYS` variables, read with `coreglass xray`.

| Context | Route | Dispatches per token | GPU ms per token |
|---:|---|---:|---:|
| 2560 | split-K | 292 | 28.89 |
| 2560 | one dispatch | 184 | 27.36 |
| 4096 | split-K | 292 | 30.94 |
| 4096 | one dispatch | 184 | 28.56 |
| 8192 | split-K | 292 | 37.01 |
| 8192 | one dispatch | 184 | 34.08 |

The one-dispatch route removes three dispatches per layer. GPU time comes from submission spans. Per-dispatch
timestamps serialize the stream on this part (about 500 ms per token), so they are used for counts and kernel names only.

## Route sweep that set the bound

Six legs per cell, one wheel (`47ffc6d7f5`), route selected by variable (`data/screen-route-sweep.jsonl`).

| Context | Split-K ms | One dispatch ms | Decode | Disjoint |
|---:|---:|---:|---:|---|
| 1024 | 28.88 | 26.11 | +10.6% | yes |
| 2048 | 29.75 | 27.17 | +9.5% | no |
| 2560 | 30.52 | 27.79 | +9.8% | yes |
| 3072 | 30.48 | 28.63 | +6.5% | no |
| 4096 | 31.50 | 29.34 | +7.4% | yes |
| 6144 | 33.47 | 32.00 | +4.6% | yes |
| 8192 | 37.26 | 33.63 | +10.8% | yes |

## Numerics

The two routes add in a different order, so they are not bit-identical to each other. In the route sweep the
64-token greedy ids matched at 2048, 2560, 4096 and 8192 keys and differed at 1024, 3072 and 6144.

Teacher-forced decode against an explicit float32 attention reference, 128 steps, release wheels:

| Context | Mean KL, main | Mean KL, this change | Top-1 changes, main | Top-1 changes, this change |
|---:|---:|---:|---:|---:|
| 2560 | 3.81e-4 | 4.22e-4 | 0 | 0 |
| 4096 | 3.69e-4 | 3.51e-4 | 0 | 0 |
| 8192 | 3.41e-4 | 4.08e-4 | 1 | 1 |

Doctests on the M6, now covering the admitted lengths:

- Fused rope + SDPA against the unfused online kernel at 2305, 4099 and 8448 keys: 0 ULP on output and KV cache.
- The BLK=4 tile against the baseline fused kernel at the same lengths: within 1 bf16 ULP on output, 0 ULP on KV cache.
- Float64 accuracy gate at 2305, 4097 and 8448 keys: 167 of 167 checks pass.
- The blocked-softmax case runs 45,419,597 checks with 0 failures (8,110,133 on main).

The full `fused_chain`, `sdpa_split` and `capability_sim m6-g18g` binaries fail on main on this part. The failing
cases and expressions are identical on main and on this change: 11, 3 and 3 cases, none added.

## A lever ruled out

The one-dispatch kernel runs one workgroup per query head, so with 32 query and 8 KV heads each KV row is loaded four
times. Sharing those loads would not help here: from 2048 to 8192 keys the route costs about 1.05 us per key, which is
about 140 GB/s of unique KV data (147.5 KB per key), already at the measured 136 GB/s stream ceiling.

## Setup

- Apple M6 (G18G B1), 32 GB. Kernel `7.3.0-m6-union+`. Driver: Borealis, Mesa 26.3.0-devel (git-6f9c4c547a).
- Wheels: `0.33.0.dev202612212229+4cbc1ec669` and `0.33.0.dev202612212303+fd2269b486`. Both match their RECORD hashes,
  and the harness refuses to run unless the two stamps differ and equal the intended commits. mlx-lm 0.31.3, same
  dependencies in both environments.
- Weights sha256: Qwen3-4B-Instruct-2507-4bit `2a73c6c248601ab904e035548abd8e6abb65ea27dcb5f342fb0a8910eb44173f`,
  Qwen3-8B-4bit `f2d29621aab300336ad645567ff38c42aac755513006ef4e8a579cf7ef5256d8`.
- Each context is prefilled once and saved; every leg is a fresh process that decodes 64 greedy tokens from that same
  cache. The first 8 intervals are dropped and the median of the remaining 55 is the leg's value.
- Legs alternate ABBA and BAAB in one job per model, through the lab GPU queue with the GPU lock held, so both arms
  share the same thermal state. `MLX_OMARCHY_DEFER_TOKENS=0`.
- No GPU timeouts were logged. Every leg opened the Vulkan device in a new process.

Commands: `scripts/abba.sh MODEL KVDIR 5 512 2560 4096 8192` (4B) and `scripts/abba.sh MODEL KVDIR 3 2560 4096 8192` (8B).
