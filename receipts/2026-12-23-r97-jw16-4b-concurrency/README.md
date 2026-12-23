# R97 — batch decode concurrency on jw16 (N=8 concurrent streams, 4B)

Row R97: batch decode with N=8 concurrent streams on jw16 over a 4-bit model,
aggregate tok/s. Done when: this concurrency receipt.

## Result (jw16 16-inch, G13C iGPU, Vulkan1, Qwen3-4B, 9-token prompt, 64 tok/stream, temp 0)

All times below are plain seconds from the server log stamps and milliseconds
from llama's per-slot `print_timing` lines (committed alongside). No other
clock basis is used.

| Arm | Launch span | Release span | Wall (first launch → last release) | Per-slot eval (ms / 64 tok) | Aggregate tok/s |
|---|---|---|---|---|---|
| N=1 | — | — | 3.627 s | 3115.83 | 20.53 (eval basis) |
| N=8 | 0.244 s (26.156→26.400) | 0.744 s (53.886→54.630) | **28.475 s** | 26583–27513 | 17.98 (time window) / 19.10 (eval basis) |

- **Batch decode does not scale on G13C Vulkan: 0.89× by time window
  (17.98 / 20.22 client solo), 0.93× on the eval basis (19.10 / 20.53).**
  Eval-basis aggregate = 2×64/27.513 + 6×64/26.583 (two slots at the long
  eval time, six at the short one).
  Either basis: no scaling, unlike the discrete-card eGPU CUDA receipt
  (`2026-12-04-r97-jw16-concurrency`, 2.68×).
- **The eight streams are concurrent, not serialized**: all 8 slots launch
  within 0.244 s and release within 0.744 s of each other. Per-stream rate
  collapses to ~11% of solo (430 ms/token vs 48.7) while the aggregate stays
  ≈ solo — the streams share the device without adding throughput.
- **GPU utilisation during the window (w18's driver counter): busy ~13.7 s
  of the 28.5 s window (~50% idle). Why the GPU idles between concurrent
  slot work is not measured — no mechanism is claimed.**

## Provenance

- Host jw16 via jw16mbp1-linux; Vulkan1 G13C; llama-server Vulkan
  1.2.0-dev build 13409.
- Runner: `/tmp/r97-jw16-4b/` on jw16 (N=1 then N=8, curl per stream,
  temp 0, 64 tokens per stream).
- Logs committed alongside: `server-n1.log`, `server-n8.log`,
  `r97-run.log`, `client-walls.txt`.
