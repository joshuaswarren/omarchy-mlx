# R97 — batch decode concurrency on 16-inch M1 Max (G13C) 4B (N=8)

Row R97: N=8 concurrent streams on a 16-inch M1 Max (G13C), 4B, aggregate tok/s.

## Result

Host: 16-inch M1 Max (G13C), Vulkan1. Model `Qwen3-4B-Q4_K_M.gguf` (2.4 GB).
`/usr/bin/llama-server` 1.0.0-dev build 12453 (`c7518dbec5`), `--device Vulkan1`, `-ngl 999`, `-t 8`, temperature 0, 64 completion tokens, 19 prompt tokens.

| Batch | Streams | Wall | Tokens | Aggregate tok/s | Decode tok/s |
|---|---|---|---|---|---|
| N=1 | 1 | 4.2 s client | 64 | 15.26 | 18.01 server |
| N=8 | 8 | 30.949 s server | 512 | 16.54 | 2.15–2.28 per slot |

Batching did not raise decode throughput: the eight per-slot decode rates sum to 17.97 tok/s against 18.01 solo. Per-slot decode fell from 18.01 to about 2.2 tok/s. Prompt time included, the batch ran at 16.54 tok/s against 15.26 solo, 8% higher.

The batch wall is the first slot launch (1:29.913) to the last release (2:00.863) in `server-n8.log`, 30.949 s, so aggregate is 512 / 30.949 = 16.54 tok/s. Two slots launched 1.32 s before the other six, and all eight finished within 0.4 s of each other. The `RESULT n8` line in `r97-run.log` divides by the slowest slot's own 30.579 s instead and prints 16.74.

The N=8 client summary was not printed: the ssh session timed out after the slots had already finished. The aggregate above is the server slot clock, not a client wall. Each response file records `completion_tokens: 64`.

## What was not used

A first run with `/usr/local/bin/llama-server` (0.6.0-dev, no device line) decoded at 4.67 tok/s. That binary did not offload. Those numbers are not this receipt.

The older receipt `receipts/2026-12-04-r97-jw16-concurrency` is a 9B model on the 5060 Ti, not this 4B run.

## Provenance

- Device pin: `--device Vulkan1` (`Apple M1 Max (G13C C0)` from `--list-devices`).
- N=1: `-c 2048 -np 1`, port 8773.
- N=8: `-c 10240 -np 8`, port 8774.
- Logs: `server-n1.log`, `server-n8.log`, `r97-run.log`.
