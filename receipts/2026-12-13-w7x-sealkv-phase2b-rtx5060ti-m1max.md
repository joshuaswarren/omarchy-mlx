# SealKV Phase 2B cross-device verification — RTX 5060 Ti + Apple M1 Max

Lane w7X, 2026-12-13. Wheel built from PR #2312 head `19c8ec312b`
(`MLX_OMARCHY_SOURCE_COMMIT` stamped; `verified=match` provenance).
Companion to `receipts/2026-12-13-sealkv-phase2-hd256-rx9070.md`
(same code, two more Vulkan drivers).

Devices:

- **NVIDIA GeForce RTX 5060 Ti** — driver 620.73.4.0, Vulkan 1.4.357
  (`nvidia_icd.json`)
- **Apple M1 Max (G13C C0)** — Borealis/Asahi (`asahi_icd.aarch64.json`)

## Parity — 23/23 on both devices

`test_sealkv_sdpa_decode.py --require-runtime --expected-rev 19c8ec312b
--expect-device <dev>`: all 23 cases pass at `max_abs = 0.007812`
(1 BF16 ULP) on RTX and M1 Max. hd256 digests are **byte-identical
across RX 9070 / RTX 5060 Ti / M1 Max** — e.g. `hd256_q8_r4_s256_t5`
= `55549b248c1c23f7`, `hd256_q4_r2_s128_t13` = `6f7465ad3a745981` on
all three drivers. Dispatch trace verified on both: 8 SealKV kernel
IDs ON, `[]` under `MLX_OMARCHY_SEALKV_FUSED=0`.

## Op-level ABBA, RTX 5060 Ti (4-pair interleaved, medians)

(`--bench` harness's child orchestration flaked on this box; legs run
directly with identical env — same child code, same order semantics.)

| Case | Phase1 | Fused | Speedup | Wins |
|---|--:|--:|--:|--:|
| hd256r4_q4_ctx512 | 328µs | 190µs | 1.73x | 3/4 |
| hd256r4_q4_ctx2048 | 721µs | 341µs | 2.12x | 4/4 |
| hd256r4_q4_ctx8192 | 2625µs | 689µs | 3.81x | 4/4 |
| hd256r4_q8_ctx8192 | 2827µs | 708µs | 3.99x | 4/4 |
| hd256r4_k4v2_ctx8192 | 3045µs | 709µs | 4.30x | 4/4 |
| hd256r8_q4_ctx512 | 383µs | 328µs | 1.17x | 4/4 |
| hd256r8_q4_ctx2048 | 650µs | 332µs | 1.96x | 3/4 |
| hd256r8_q4_ctx8192 | 6699µs | 708µs | 9.46x | 4/4 |
| hd256r8_q8_ctx8192 | 5855µs | 514µs | 11.39x | 4/4 |
| hd256r8_k4v2_ctx8192 | 5721µs | 559µs | 10.23x | 4/4 |

Fused times at `r4` are ~3x slower than RADV's (~689µs vs ~231µs at
ctx8192) — NV proprietary vs RADV codegen; still a large absolute win
at every depth. `r8` fused times are near-parity with RADV.

## E2E `Qwen3.8-9B-mlx-4Bit` on M1 Max iGPU, ctx=8192

`--seal-kv --kv-bits {4|8} --kv-vbits 2`, greedy, 4 warmup + 32 timed
decode tokens, fresh process per leg. **All arms share one digest
`fbb9f471a202` — greedy token-identical to dense BF16.**

| Arm | Phase 1 | Fused | Speedup |
|---|--:|--:|--:|
| BF16 (dense ref) | — | 46.78 t/s | — |
| SealKV Q4 | 33.75 | **50.98** | 1.51x |
| SealKV Q8 | 32.87 | **50.87** | 1.55x |
| SealKV K4V2 | 33.93 | **51.15** | 1.51x |

Fused SealKV is ~9% faster than dense BF16 e2e on M1 Max while using a
fraction of the KV memory.

## Patch bug found and fixed (same commit)

`mlx-lm-sealkv.patch`'s `maybe_quantize_kv_cache` read `c.offset`
before the capability gate — hybrid models (qwen3_5's 24 GDN
`ArraysCache` + 8 attn layers) crash with
`'ArraysCache' object has no attribute 'offset'` on every `--seal-kv`
run. Stock guarded `hasattr(c, "to_quantized")` first. Reordered:
capability check (`to_sealed`/`to_quantized`) → offset check → convert.
Verified: dry-run + real apply to pristine mlx-lm 0.32, AST clean, e2e
legs above produced with the fixed ordering.

## E2E `Qwen3.8-9B-mlx-4Bit` on RTX 5060 Ti, ctx=8192 (added)

Same harness, same digest `fbb9f471a202` (token-identical to dense
BF16 on RTX and to every M1 Max arm):

| Arm | Phase1 | Fused | Speedup | vs dense BF16 35.61 |
|---|--:|--:|--:|--:|
| Q4 | 29.38 | 67.87 | 2.31x | 1.91x |
| Q8 | 28.39 | 65.70 | 2.31x | 1.85x |
| K4V2 | 28.00 | 66.54 | 2.38x | 1.87x |

Fused SealKV nearly 2x's dense BF16 e2e on RTX — third device, second
vendor, identical token stream.
