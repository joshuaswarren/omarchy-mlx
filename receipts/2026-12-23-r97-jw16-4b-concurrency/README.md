# R97 — batch decode concurrency on jw16 (G13C) 4B (N=8)

Row R97: N=8 concurrent streams on jw16 over a 4-bit model, aggregate tok/s.

## Result

Host jw16 (16-inch M1 Max, G13C), Vulkan1 device pin. Model `Qwen3-4B-Q4_K_M.gguf`
(2.4 GB, `~/models/qwen3-4b/`). `/usr/bin/llama-server` **1.2.0-dev build 13409
(`e2dd959dea`)** — newer than the build yesterday's M1 Max receipt used (12453);
that binary has since been upgraded on jw16. `--device Vulkan1`, `-ngl 999`, `-t 8`,
temperature 0, 64 completion tokens, 9-token prompt ("Hello").

| Batch | Streams | Wall (server decode) | Tokens | Aggregate decode tok/s | Per-slot |
|---|---|---|---|---|---|
| N=1 | 1 | 3.12 s | 64 | **20.22** | 20.22 |
| N=8 | 8 | 27.51 s (slot window) | 512 | **18.61** | 2.29 |

Client walls (`client-walls.txt` + resp mtimes): N=1 3.63 s client → 17.62 tok/s
including connect; the N=8 client wall line was lost when the ssh window closed at
the `wait` — the aggregate above uses the server slot clock (first launch to last
release), the same basis as yesterday's M1 Max receipt. All 8 response files carry
`completion_tokens: 64` (512 total).

Batching did **not** raise decode throughput on G13C: aggregate 18.61 vs 20.22 solo
(**0.92×**), per-slot 2.29 tok/s. Consistent with the 2026-12-22 M1 Max receipt
(0.998× there): M1 Max decode is memory-bandwidth-bound; batch slots time-share the
bandwidth rather than parallelize. Contrast the older jw16 receipt
(`2026-12-04-r97-jw16-concurrency`): 9B on the RTX 5060 Ti eGPU scaled **2.68×** at
N=8 — discrete-GPU batching wins, integrated M1 Max does not.

## Provenance

- Device pin: `--device Vulkan1` (`Apple M1 Max (G13C C0)`, 31884 MiB, idle — the
  only other Vulkan client, SelfForge-30B, held Vulkan0/B60).
- N=1: `-c 2048 -np 1`, port 8773. N=8: `-c 10240 -np 8`, port 8774.
- Runner: `/tmp/r97run.sh` on jw16 (faithful to the 12-22 M1 Max protocol).
- Graphs reused 62 at N=8 (no re-alloc); prompt eval 217–244 ms per slot.
- Logs committed alongside: `server-n1.log`, `server-n8.log`, `r97-run.log`,
  `client-walls.txt`.

## Notes

- The window opened because Vulkan1 was free; the run shared nothing with the two
  live llama-servers (darkhorse meetings on port 8080 CPU-style, SelfForge-30B on
  Vulkan0/B60).
- Aggregate decode at N=8 = 512 / 27.51 s = 18.61; equivalently 8 slots × 2.29
  tok/s = 18.32 (slot-window rounding).
