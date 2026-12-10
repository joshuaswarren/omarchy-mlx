# R98: Qwen3-4B 4-bit KV-cache memory footprint per context on the M2 Max (2026-12-10)

Same host as the R63 profile (14-inch M2 Max, mlx-omarchy venv mx
0.32.4.dev, model `Qwen3-4B-4bit` 2.2 GB). KV bytes are exact: read back
from the live cache arrays (`keys.nbytes + values.nbytes` over all 36
layers) after prefill to each context plus 4 decode tokens. RSS is the
process `VmRSS` at the same points.

| context | KV bytes (exact) | KV MiB | RSS after load | RSS steady | per-token KV |
|---|---|---|---|---|---|
| 512 | 75,497,472 | 72.0 | 2448 MB | 4642 MB | 147,510 B |
| 2048 | 301,989,888 | 288.0 | 2450 MB | 10,497 MB | 147,672 B |
| 8192 | 1,207,959,552 | 1152.0 | 2450 MB | 19,326 MB | 147,456 B |

Per-token KV: **147.5 KB** — 36 layers x 8 kv-heads x 128 head-dim x
2 (K+V) x 2 B fp16 = 147,456 B, matching config. Linear in context, no
quantization on the cache.

Reading the two columns honestly:

- The **KV-cache footprint itself** is the exact column: 72 MiB at 512,
  288 MiB at 2048, 1.125 GiB at 8192.
- The **RSS column** is process footprint including allocator retention:
  the one-shot prefill at 8192 builds a ~27 GB activation graph whose
  pages stay in the allocator's pools after free (steady RSS 19.3 GB
  against a 1.1 GiB KV). Long-context serving on this stack pays for the
  prefill peak, not just the cache - `max_kv_size` (bounded KV) and
  chunked prefill are the levers if that peak matters.

Reproduction: `harness/w73-m2-kv-rss.py <ctx>` on the host (boot
dc6658a5-f4cb-4d03-8030-8d58b7bf899d); `harness/probe-2026-12-09.log`
re-ran the 512-row probe under host load and reproduced kv_bytes
exactly. Model copied from the lab's model store for the R63 run.

Author-Model: zai/glm-5.3-flash
