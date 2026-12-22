# R97 — batch decode concurrency on jw16 4B (N=8)

Row R97: N=8 concurrent streams on jw16, 4B, aggregate tok/s.

## Result

Host jw16 (M1 Max, Vulkan1). Model `Qwen3-4B-Q4_K_M.gguf` (2.4 GB).
`/usr/bin/llama-server` 1.0.0-dev build 12453 (`c7518dbec5`), `--device Vulkan1`, `-ngl 999`, `-t 8`, temperature 0, 64 completion tokens, 19 prompt tokens.

| Batch | Streams | Wall | Tokens | Aggregate tok/s | Decode tok/s |
|---|---|---|---|---|---|
| N=1 | 1 | 4.2 s client | 64 | 15.26 | 18.01 server |
| N=8 | 8 | 30.579 s server | 512 | 16.74 | 2.15–2.28 per slot |

N=8 did not raise aggregate throughput. Solo decode is 18.01 tok/s. Eight overlapping slots finished within 0.4 s of each other, and the slowest slot took 30.579 s, so aggregate is 512 / 30.579 = 16.74 tok/s. Per-slot decode fell from 18.01 to about 2.2 tok/s.

The N=8 client summary was not printed: the ssh session timed out after the slots had already finished. The aggregate above is the server slot clock, not a client wall. Each response file records `completion_tokens: 64`.

## What was not used

A first run with `/usr/local/bin/llama-server` (0.6.0-dev, no device line) decoded at 4.67 tok/s. That binary did not offload. Those numbers are not this receipt.

The older receipt `receipts/2026-12-04-r97-jw16-concurrency` is a 9B model on the 5060 Ti, not this 4B run.

## Provenance

- Device pin: `--device Vulkan1` (`Apple M1 Max (G13C C0)` from `--list-devices`).
- N=1: `-c 2048 -np 1`, port 8773.
- N=8: `-c 10240 -np 8`, port 8774.
- Logs: `server-n1.log`, `server-n8.log`, `r97-run.log`.
