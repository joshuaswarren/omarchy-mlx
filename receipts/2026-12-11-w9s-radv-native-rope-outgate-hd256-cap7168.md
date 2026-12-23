# RADV GFX1201 — native rope+SDPA HD256 outgate cap 2048 -> 7168

Date: 2026-12-11. Lane: w9S. Host: m2-linux-lan (aarch64, RX 9070
eGPU, RADV GFX1201, Mesa 26.3.1). Model: Qwen3.8-2B-mlx-4Bit.
Follow-up to receipts/2026-12-11-w9s-radv-native-rope-outgate-hd256.md
(PR #2135); review pass w7K.

## Change

`sdpa_online_rope_max_keys` GFX1201 HD=256+outgate: 2048 ->
`kSdpaNativeRopeHd256MaxKeys` (7168) when `sdpa_native_rope_hd256_part`
admits the part (unchanged: 319 when the native kernel is opted out).
7168 is the kernel's own bound — `rp.matrix_k` is `k_len` and the
dispatch requires `matrix_k <= 7168` for the `s_stream` shared array
(`kStreamKeys` in sdpa_decode_native_rope.comp). The constant is now
shared: `kSdpaNativeRopeHd256MaxKeys` in device.h is read by the cap,
the `matrix_k` gate in primitives.cpp, and the capsim pin, so the cap
cannot drift above the dispatch bound. Past 7168 the fold declines
and the unfused triple runs, same as pre-#2135.

## Parity — admission standard (fp32 logits, not just ids)

Fused (`_MAX_KEYS=7168`) vs env-forced unfused (`_MAX_KEYS=0`), 40
decode steps, full fp32 logit rows (248320 wide):

| ctx   | regime                          | differing logits / 40 x 248320 |
|-------|---------------------------------|--------------------------------|
| 4096  | fused throughout                | 0 (bitwise equal)              |
| 6144  | fused throughout                | 0 (bitwise equal)              |
| 7100  | fold disengages at k_len 7168 mid-run | 0 (bitwise equal)        |

Greedy ids_sha (64 tok) identical to unfused at ctx 2048
(1c3518bdda7a), 4096 (71af411a1755), 6144 (303a2ea4f2a2), 7100
(ecb2e6b210c8). Post-change default arm at ctx2048 identical to
unfused and to `NATIVE_ROPE=0` (which routes the unfused triple at
this k_len — cap 319 restored by the part-gate coupling).

## ABBA (decode tok/s, fused = _MAX_KEYS=7168 vs unfused = _MAX_KEYS=0)

Positive at every measured context. One-session legs (interleaved
fA/uA/uB/fB per ctx, same build):

| ctx   | unfused legs      | fused legs        | delta  |
|-------|-------------------|-------------------|--------|
| 1792  | 94.2 / 91.0       | 113.2 / 113.8     | +23%   |
| 2048  | 93.4 / 89.4       | 99.3 / 109.4      | +14%   |
| 4096  | 34.2 / 34.8       | 44.9 / 43.7       | +28%   |
| 6144* | 33.5 / 32.1       | 39.2 / 39.5       | +20%   |

*ctx6144 legs are from the preceding same-build session (2 legs/arm);
the rest are 2 legs/arm in one session. Per-arm spread reaches ~10
tok/s within a ctx (fused 99.3-109.4 at 2048), so deltas carry
~+/-5-10% session noise.

The #2135-era table suggested +8% at 1792 vs +30% at 2048. In-session
the discontinuity dissolves: unfused is ~flat across the boundary
(92.6 -> 91.4 mean) and the fused arm declines smoothly (113.5 ->
104.4) as the fixed prologue savings amortize over the growing SDPA.
The apparent jump was cross-session drift in both arms, not a regime
change.
