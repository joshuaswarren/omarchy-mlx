# R98: KV-cache memory footprint per ctx, Qwen3-4B-Instruct-2507-4bit

Measured on the 13-inch M1 (jwm1, T8103, 16 GB), kernel Linux aarch64,
mlx-omarchy wheel `0.32.4.dev202612051204+6313140cd` (provenance-verified:
libmlx.so matches the wheel RECORD), system Asahi ICD
(`asahi_icd.aarch64.json` — the packaged Honeykrisp ICD binds no device on
this host). Process RSS via `VmRSS`/`ru_maxrss`; exact KV bytes summed from
`make_prompt_cache` buffers after prefill.

Model resident (weights + tokenizer + first forward): **2512 MiB RSS**.

| ctx | KV cache bytes | per token | peak RSS | RSS delta vs base |
|---:|---:|---:|---:|---:|
| 512 | 72.0 MiB (75,497,472 B) | 147,456 B | 3,628 MiB | +1,119 MiB |
| 2,048 | 288.0 MiB (301,989,888 B) | 147,456 B | 4,303 MiB | +1,795 MiB |
| 8,192 | 1,152.0 MiB (1,207,959,552 B) | 147,456 B | 6,968 MiB | +4,460 MiB |

KV cache is exactly linear: **147,456 B/token = 144 KiB/token**
(36 layers × 8 KV heads × 128 head-dim × K+V × 2 B), i.e.
**72 MiB per 512 ctx, ~1.13 GiB at 8,192 ctx**.

## What RSS delta adds on top of the KV bytes

The RSS delta is the *scheduling* number, not the cache itself: each ctx
step's peak includes the prefill's temporaries — the final logits tensor
(ctx × 151,936 vocab × 4 B: 311 MiB at 512, 1.24 GB at 2,048), attention
and MLP intermediates, and the Vulkan backend's device allocations. At
8,192 ctx the cache is 1.13 GiB but the process carries ~4.4 GiB over
baseline; a single-shot (unchunked) 8,192 prefill OOMs this 16 GB host's
GPU heap outright (`VK_ERROR_OUT_OF_DEVICE_MEMORY`, first run).

Method note: the 8,192 row prefilled in 512-token chunks so logits stay
bounded; KV bytes are chunking-independent.

## Caveats

- RSS is cumulative (`ru_maxrss`/VmRSS): each row's delta includes prior
  steps' retained memory; cache buffers were freed between rows
  (`mx.clear_cache()`), so the per-row KV figure is exact even where the
  RSS peak is cumulative.
- Numbers are for the 4-bit MLX build of Qwen3-4B on this host's driver;
  KV bytes are layout-determined and host-independent, RSS deltas are not.

Probe: `/tmp/r98_probe2.py` on jwm1 (flock `/tmp/m1-gpu.lock` held);
runs `model(prompt, cache)` in ≤512-token chunks then reads back every
layer's `keys.nbytes + values.nbytes`.
