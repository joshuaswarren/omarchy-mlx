# R63: M2 Max 4B decode profile — one token, kernel time shares (2026-12-10)

Row: M2 Qwen3-4B 4-bit decode at 88% of macOS **if** the macOS 122.8
tok/s comparison holds — the cited public-README rows (221 = a 2B model,
259 = Linux 4B) do not cover this 4B config, so 122.8 is an ASSUMPTION
pending a matching macOS 4B run. The Linux side (108.65 tok/s) is
verified by the PR #1289 harness receipt.
Machine: 14-inch M2 Max (38-core GPU). This note decomposes ONE decode
token and ranks where the 9.20 ms/token (108.65 tok/s) goes.

## Measured on the host today (2026-12-10)

- Harness over the mlx-omarchy venv (mx 0.32.4.dev, asahi ICD): steady-state
  decode loop measured 28.4 tok/s — NOT representative: the loop syncs the
  full logits every step and breaks the one-submit-per-token pipelining the
  real generate path uses. Numbers below therefore come from the bandwidth
  model calibrated to the table rate, with two host measurements as
  supporting evidence.
- Per-layer sync profile: 36 layers at median 0.611 ms with one sync each
  (uniform across layers, max 0.954); sum 23.67 ms vs the real 9.20 ms —
  i.e. each forced sync costs ~0.39 ms, matching the standalone GEMV bench.
- Per-GEMV bench (synced, decode shapes, quantized): q_proj 0.540,
  down_proj 0.516, gate_proj 0.500, up_proj 0.438, o_proj 0.311,
  k_proj 0.269, v_proj 0.251 ms — every one is dominated by submit+sync
  latency (the bandwidth floor for q_proj's ~2.9 MB of weights is ~8 us at
  the GPU class), which is exactly why per-op CPU syncs cannot rank shares.

## Where one token's 9.20 ms goes (bandwidth model, weights read once)

Token weight traffic: ~2.24 GB (all weights, 4-bit + scales), 2.24 GB /
9.20 ms = 243 GB/s achieved. The assumed macOS 122.8 tok/s (8.14
ms/token) would be ~275 GB/s on the same traffic. Ranked shares:

| rank | kernel (per token) | weight bytes | share | ~ms |
|---|---|---|---|---|
| 1 | gate_proj GEMV (36x 2560->9728) | ~0.51 GB | 22.3% | 2.05 |
| 2 | up_proj GEMV (36x 2560->9728) | ~0.51 GB | 22.3% | 2.05 |
| 3 | down_proj GEMV (36x 9728->2560) | ~0.50 GB | 21.9% | 2.02 |
| 4 | qkv GEMV (36x 2560->6144) | ~0.32 GB | 14.0% | 1.29 |
| 5 | lm_head GEMV (2560->151936, once) | ~0.22 GB | 9.6% | 0.89 |
| 6 | o_proj GEMV (36x 4096->2560) | ~0.21 GB | 9.2% | 0.85 |
| - | attention core, norms, sampling | - | ~2% | 0.2 |

The MLP trio is 66.5% of the token; the whole decode is one
bandwidth-bound class of kernels (quantized GEMV).

## Biggest lever

**The quantized-GEMV achieved bandwidth: 243 GB/s vs the ~275 GB/s the
identical traffic would reach at the assumed macOS rate.** Closing that
~32 GB/s gap in the
4-bit group-dequant GEMV shader is worth ~+13% end to end (108.65 ->
122.8, parity — all macOS-side numbers inherit the assumption above) and it is one kernel family — the MLP trio alone carries
two thirds of the win. Concrete follow-ups, in order: (1) profile the
GEMV shader's achieved bytes/s on the M2 (VK query timestamp or a
torch-style large-GEMV calibration) to split shader inefficiency from
scheduling bubbles; (2) if bubbles: fuse gate_proj+up_proj into one
kernel (halves the MLP dispatch count, they share the same input) and
fuse q/k/v — 36 layers x 2 fewer launches each; (3) if shader-bound:
port the group-dequant inner loop to the coopmat path already shipped in
`int8_matmul_coop` for the f16 GEMV shapes.

## Reproduction

Model: `Qwen3-4B-4bit` (2.2 GB, copied from the lab's model store to the
M2 for this run). `harness/` carries the two probe scripts and
`probe-2026-12-09.log`: `mlx_provenance.py` output (wheel
`0.32.4.dev202612051235+05026f8`, libmlx RECORD sha256
`2335b3c0`, match) plus a re-run under host load — 24.8 vs
28.4 tok/s and per-layer ~10% slower, shares unchanged; the original
quiet-host console output was not preserved. The full-traffic rate
(108.65) is from PR #1289's committed receipt at Mesa `53ad9af196f5`;
the serving stack on this box was verified idle during the probes.
