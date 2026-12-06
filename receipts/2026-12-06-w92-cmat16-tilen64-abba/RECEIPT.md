# w92: CMAT16 TILE_N=64 vs 32 ABBA — RX 9070 (Navi 48), pp2048

- Source: joshuaswarren/omarchy-mlx `dc6e5c3` (PR #1886, env-gated `MLX_OMARCHY_QMM_CMAT16_TILEN=32|64`, default 32)
- Wheel: `mlx_omarchy-0.32.4.dev202612061833+dc6e5c3` (all four legs, same wheel both arms; provenance verified: match)
- Device: AMD Navi 48 eGPU (`0001:05:00.0`, amdgpu), Vulkan via system `radeon_icd.json` (`VK_DRIVER_FILES` pinned); warning line: "radv is not a conformant Vulkan implementation"
- Host: jw14m2-class M2 eGPU box (placeholder; queue serialized via `/tmp/m2-gpu.lock` gpu-turn, nonce `71554d4dc34b578274b8c499a061f4b2`, GPU-WATCH rc=0)
- Model: `mlx-community/Qwen3-4B-Instruct-2507-4bit` (HF cache)
- Driver: `stream_generate`, prefill = time-to-first-token over exact 2048-id prompt (prompt_tokens=2048 verified); decode = 64-token greedy pinned
- Order: A1 B1 B2 A2; A = env unset (TILE_N=32 default), B = `MLX_OMARCHY_QMM_CMAT16_TILEN=64`

## Result

| leg | TILEN | prefill_s | prefill tok/s | ids_sha256_16 | decode t/s |
|-----|-------|-----------|---------------|---------------|------------|
| A1 | 32 | 1.554797 | 1317.21 | fe191e2d6f413a60 | 40.11 |
| B1 | 64 | 1.215549 | 1684.84 | fe191e2d6f413a60 | 40.61 |
| B2 | 64 | 1.202995 | 1702.42 | fe191e2d6f413a60 | 41.18 |
| A2 | 32 | 1.332642 | 1536.80 | fe191e2d6f413a60 | 40.02 |

- Mean: N32 1427.0 t/s vs N64 1693.6 t/s → **N64 = 1.187x (18.7% faster)**. Hypothesis confirmed on Navi 48.
- Greedy token IDs bit-identical across all legs (`fe191e2d6f413a60`); last-token argmax/top10 matched — the widened tile never reorders an output's ascending-k accumulation chain.
- Decode unchanged (~40 t/s) as expected — change is prefill-only.
- Companion result: STEP_K=64 falsified at 0.811x (#1873, receipt `2026-12-06-w92-cmat16-stepk64-abba.md`). Doubling the staged-K footprint hurt; doubling the column tile helped — the N dimension is where the dequant amortization lives on RADV.
- Artifacts: `~/scratch/w92-cmat16-abba/{driver.py,run.sh,legs/*.json}` on the bench host.
- Note: an earlier aborted attempt wrote stale `B1/B2/A2` JSONs from a previous K64 run into the legs dir; it was cleared before this run and all four legs above were produced fresh under nonce `71554d4dc34b…` on wheel `+dc6e5c3`.

## Prefill-size sweep (same wheel `+dc6e5c3`, same host, TILEN env arm only)

`driver.py` identical; N32 column = same wheel with `MLX_OMARCHY_QMM_CMAT16_TILEN` unset (default 32), N64 column = env `=64`. 16-token decode tail each.

| prompt tokens | N32 prefill t/s | N64 prefill t/s | ratio |
|---------------|-----------------|-----------------|-------|
| 512           | 730.18          | 752.22          | 1.03x |
| 1024          | 675.40          | 796.16          | 1.18x |
| 2048          | 1540.62         | 1707.07         | 1.11x |
| 4096          | 1281.79         | 1330.62         | 1.04x |

Decode ~33–48 t/s at every size, unchanged across arms. The pp4096
legs ran under queue nonce `525abf2138339de6098377402c0351aa`
(GPU-WATCH rc=0); greedy IDs bit-identical across the two arms
(`683bc79b434e3513`). N64 never loses at any measured size.
