# R97 — batch decode concurrency on jw16 (N=8 concurrent streams)

Row R97: batch decode with N=8 concurrent streams on jw16 over a 4-bit model,
aggregate tok/s. Done when: this concurrency receipt.

## Result (5060 Ti eGPU, CUDA, Qwen3.5-9B-Q4_K_M, 24 kHz)

| Batch | Streams | Wall | Tokens generated | Aggregate tok/s | Mean per-stream |
|---|---|---|---|---|---|
| N=1 | 1 | 1.2 s | 64 | **53.14** | 63.73 |
| N=8 | 8 | 3.6 s | 512 | **142.41** | 27.95 |

- Aggregate throughput scales **2.68×** from N=1 to N=8 (continuous batching;
  8 slots, context 9 KiB total, temp 0, 64 tokens per stream, 8 CUDA streams
  one client each).
- Per-stream decode drops to ~44% of solo (26.8–31.3 tok/s each) — the card
  spends its throughput on the batch.
- Server per-slot at N=8: 31.95 ms/token, graphs reused 62 (no re-alloc).

## Provenance

- Host jw16 (16-inch M1 Max, Aurora 7.1.12), eGPU RTX 5060 Ti 16 GB (CUDA).
- llama.cpp `llama-server` build 258 (`a4e5552db`), `-ngl 999`, PLE-only
  style offload n/a for this GGUF (full offload), `-t 8`.
- Runner: `/tmp/w7b-r97-concurrency.sh` on jw16 (N=1 then N=8, curl-per-
  stream, wall bracketed at client side).
- Logs committed alongside: `server-n1.log`, `server-n8.log`,
  `r97-run.log` (the RESULT lines).

## Notes

- Aggregate tok/s = total completion tokens across all streams / client
  wall time. The N=1 wall includes curl connect overhead, so the server's
  own single-stream figure (63.73) is the cleaner solo reference.
- The same 24-token prompt per stream; greedy.
