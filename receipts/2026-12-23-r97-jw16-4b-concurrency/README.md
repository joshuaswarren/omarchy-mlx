# R97 — batch decode concurrency on jw16 (N=8 concurrent streams, 4B)

Row R97: batch decode with N=8 concurrent streams on jw16 over a 4-bit model,
aggregate tok/s. Done when: this concurrency receipt.

## Result (jw16 16-inch, G13C iGPU, Vulkan1, Qwen3-4B, 9-token prompt, 64 tok/stream, temp 0)

All times below are plain seconds from the server log stamps and milliseconds
from llama's per-slot `print_timing` lines (committed alongside). Two clock
bases appear and are always named: the server's own `eval time` (what the
solo figure quotes) and the client's first-launch-to-last-release wall, which
also covers prompt reading and queueing. The client timer in `r97-run.log`
failed (wall=0.00 s for N=1, wall=5849.01 s for N=8 — `client-walls.txt`
has the client wall for N=1 only), so walls come from the server stamps
and only the server logs count.

| Arm | Launch span | Release span | Wall (first launch → last release) | Per-slot eval (ms / 64 tok) | Aggregate tok/s |
|---|---|---|---|---|---|
| N=1 | — | — | 3.627 s | 3115.83 | 20.53 (eval basis) |
| N=8 | 0.244 s (26.156→26.400) | 0.744 s (53.886→54.630) | **28.475 s** | 26583–27513 | 17.98 (time window) / 19.10 (eval basis) |

- **Batch decode does not scale on G13C Vulkan: 1.02× by the server
  window, first launch to last release (17.98 / 17.65 — solo by the same
  window is 64 / 3.627 s = 17.65 tok/s), 0.93× on the eval basis
  (19.10 / 20.53, computed from the server's eval times, 64 tokens each).** The earlier 0.89× divided
  the N=8 wall by the solo eval-time rate — two different bases.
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
  `server-n1.log`, `server-n8.log`, `client-walls.txt` (`r97-run.log` is
  committed for completeness; its own client timer failed — wall=0.00 s at
  N=1, wall=5849.01 s at N=8 — and no RESULT line from it is used).
