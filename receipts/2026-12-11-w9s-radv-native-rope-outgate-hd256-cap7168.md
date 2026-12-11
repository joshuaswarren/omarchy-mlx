# RADV GFX1201 — native rope+SDPA HD256 outgate cap 2048 -> 7168

Date: 2026-12-11. Lane: w9S. Host: m2-linux-lan (aarch64, RX 9070
eGPU, RADV GFX1201, Mesa 26.3.1). Model: Qwen3.8-2B-mlx-4Bit.
Follow-up to receipts/2026-12-11-w9s-radv-native-rope-outgate-hd256.md
(PR #2135).

## Change

`sdpa_online_rope_max_keys` GFX1201 HD=256+outgate: 2048 -> 7168 when
`sdpa_native_rope_hd256_part` admits the part (unchanged: 319 when the
native kernel is opted out). 7168 is the kernel's own bound —
`rp.matrix_k` is `k_len` and the dispatch requires `matrix_k <= 7168`
for the `s_stream` shared array, so the cap now covers the kernel's
entire domain. Past 7168 the fold declines and the unfused triple
runs, same as pre-#2135.

## Parity (greedy ids_sha, 64 tok decode vs env-forced unfused)

| ctx   | k_len reach | fused == unfused |
|-------|-------------|------------------|
| 2048  | ~2112       | yes (1c3518bdda7a) |
| 4096  | ~4160       | yes (71af411a1755) |
| 6144  | ~6208       | yes (303a2ea4f2a2) |
| 7100  | 7196 (fold disengages at 7168 mid-run) | yes (ecb2e6b210c8) |

Post-change default arm at ctx2048: `1c3518bdda7a`, identical to
unfused and to `MLX_OMARCHY_SDPA_NATIVE_ROPE=0` (which now routes the
unfused triple at this k_len — cap 319 restored by the part-gate
coupling).

## ABBA (decode tok/s, fused = _MAX_KEYS=7168 vs unfused = _MAX_KEYS=0)

| ctx   | unfused            | fused                 | delta  |
|-------|--------------------|-----------------------|--------|
| 2048  | 81.8 / 92.4 / 86.4 / 88.6 (~87) | 115.0 / 99.4 / 113.0 / 115.2 (~114) | ~+30% |
| 4096  | 39.2 / 38.6        | 46.6 / 48.0           | ~+22%  |
| 6144  | 33.5 / 32.1        | 39.2 / 39.5           | ~+20%  |

The win grows with context because the unfused arm pays two standalone
FastRopeNorm dispatches plus a separate KV write per layer per token,
while the fused kernel writes the roped row inside the SDPA dispatch.

## Notes

- Bit-exactness needs no re-derivation: the kernel's arithmetic is
  position-independent in the same way the unfused triple is, and the
  ids hash agrees at every measured ctx including the 7168-boundary
  crossing.
- Prior capped behaviour (2048) was a conservative verification bound,
  not a kernel limit.
