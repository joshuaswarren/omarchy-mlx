# SealKV Phase 3 Fused GPU Block Sealing — RX 9070 Verification Receipt

- **Date:** 2026-12-13
- **Measured wheel commit:** `d5bf103560d930253a9f7407df88fdf63ca91b89` (`d5bf103`, C++/GLSL/patches byte-identical to PR head; `5602aa0` scoped the trace assertion after input eval and this commit adds the receipt only)
- **Hardware:** AMD Radeon RX 9070 (`RADV GFX1201`, external GPU over USB4/PCIe)
- **Software stack:** Linux `7.3.0-6-1-egpu-ARCH`, Mesa `26.3.1-arch1.3` (`radeon_icd.json`), Vulkan API `1.4.363`
- **Loaded wheel provenance:**
  `provenance: mlx-omarchy 0.32.4.dev202612131234+d5bf103 mx=0.32.4.dev202612131234+d5bf103 verified=match harness=5602aa0 core.cpython-314-aarch64-linux-gnu.so=sha256:4bf1787fcc230cef libmlx.so=sha256:88f3b3093615b104`
- **GPU idle check before run:** `gpu_busy_percent = 0`

## 1. Live GPU 0-Bit Exact Parity & 15->1 Dispatch Trace (`--require-runtime`)

Command:
```bash
VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/radeon_icd.json \
  python tests/test_sealkv_seal_blocks.py --require-runtime \
  --expected-rev d5bf103 --expect-device "RX 9070"
```

- **Offline contract & dual-compiler shader verification:** 2/2 passed (`sealkv_seal_blocks_bf16.comp` passes `glslc --target-env=vulkan1.3 -O`, `spirv-val --target-env vulkan1.3`, and `glslangValidator -V`).
- **Existing `mlx_lm` SealKV contract test (`tests/test_mlx_lm_sealkv.py`):** 4/4 passed.
- **Live GPU 0-bit exact parity against Python/MLX Phase 1 `_seal_pending` (`mx.mean` + `_quant_offset` + residual sub + `mx.quantize`):** **11/11 passed with 0 differing bits across all 4 outputs (`q`, `scales`, `biases`, `mean`)**:

| Case | Differing Bits (`q / scales / biases / mean`) | Output SHA256[:16] |
|---|---|---|
| `q4_g64_d128_n16` | `0 / 0 / 0 / 0` | `b9730a737faf85f8` |
| `q4_g64_d128_n64_slice` (non-contiguous `x[..., :N, :]`) | `0 / 0 / 0 / 0` | `60a5661df8adb41c` |
| `q8_g64_d128_n256_slice` | `0 / 0 / 0 / 0` | `fbd7cb0830341e62` |
| `q2_g64_d128_n256_slice` | `0 / 0 / 0 / 0` | `5ca6329adbe4d0b9` |
| `q4_g64_d256_n256_slice` | `0 / 0 / 0 / 0` | `e22489ca47ddbbfc` |
| `q8_g64_d256_n2048` | `0 / 0 / 0 / 0` | `d41b35bfed63f253` |
| `q2_g64_d256_n64_slice` | `0 / 0 / 0 / 0` | `949cd62b200e6561` |
| `q4_g32_d128_n64` | `0 / 0 / 0 / 0` | `3c6b6409a61b183e` |
| `q4_g32_d64_b2_n32` (`B=2`) | `0 / 0 / 0 / 0` | `1a954b1a135fa22e` |
| `q4_g64_d128_zeros` | `0 / 0 / 0 / 0` | `84ff92691f909a05` |
| `q4_g64_d128_const` | `0 / 0 / 0 / 0` | `6cb3ab9975447d9f` |

- **Dispatch trace (`MLX_OMARCHY_TRACE_DISPATCH=1`):**
  - Default ON: `total_disps=1`, `SealKvSealBlocksBF16` (`kernel=1508`) present.
  - Kill switch (`MLX_OMARCHY_SEALKV_SEAL_FUSED=0`): `total_disps=15`, `kernel=1508` absent.

## 2. Op-Level Matched 4-Pair Interleaved ABBA (`--bench --pairs 4`)

Command:
```bash
VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/radeon_icd.json \
  python tests/test_sealkv_seal_blocks.py --bench --pairs 4 \
  --expected-rev d5bf103 --expect-device "RX 9070"
```

Per-tensor median latency in microseconds across decode-step sealing (`N=16`, every 16th token) and prefill sealing (`N=512..8192`). Each pair alternates arm order (`AB`, `BA`, `AB`, `BA`). **10/10 shapes, 40/40 pairs unanimously faster:**

| Case | Unfused Median (us) | Fused Median (us) | Speedup | Pair Wins | Raw Unfused Legs (us) | Raw Fused Legs (us) |
|---|---:|---:|---:|---:|---|---|
| `dec16_hd128_q4` | 134.47 | 33.78 | **3.98x** | 4/4 | `135.37, 134.47, 129.05, 126.18` | `33.84, 32.65, 33.78, 33.10` |
| `dec16_hd128_q8` | 138.98 | 35.26 | **3.94x** | 4/4 | `138.98, 139.94, 129.38, 123.63` | `35.08, 35.26, 37.27, 33.07` |
| `dec16_hd128_q2` | 139.51 | 35.83 | **3.89x** | 4/4 | `139.51, 139.56, 125.35, 120.39` | `34.90, 35.83, 36.95, 32.99` |
| `dec16_hd256_q4` | 154.17 | 36.23 | **4.26x** | 4/4 | `155.16, 154.17, 141.84, 132.29` | `35.63, 36.23, 37.85, 34.44` |
| `pf512_hd128_q4` | 263.97 | 95.19 | **2.77x** | 4/4 | `291.16, 255.24, 263.97, 262.12` | `92.44, 95.19, 100.96, 89.40` |
| `pf2048_hd128_q4` | 566.77 | 208.16 | **2.72x** | 4/4 | `595.80, 554.21, 566.77, 491.04` | `208.16, 176.27, 210.07, 192.87` |
| `pf8192_hd128_q4` | 1897.65 | 547.59 | **3.47x** | 4/4 | `1855.38, 1923.99, 1897.65, 1851.42` | `547.59, 550.26, 537.65, 519.35` |
| `pf2048_hd256_q4` | 603.89 | 220.05 | **2.74x** | 4/4 | `603.89, 602.13, 602.14, 654.37` | `220.05, 187.95, 227.41, 219.12` |
| `pf8192_hd256_q4` | 2061.23 | 610.64 | **3.38x** | 4/4 | `2061.23, 1984.89, 2029.51, 2073.80` | `592.18, 610.64, 599.05, 650.65` |
| `pf8192_hd256_q8` | 2218.25 | 655.64 | **3.38x** | 4/4 | `2218.25, 2054.29, 2386.47, 2089.33` | `655.64, 655.66, 646.88, 644.00` |

Extrapolated across 36 layers (72 K+V tensors):
- Decode every-16th-token sealing (`N=16, hd=128, Q4`): ~9.68 ms -> ~2.43 ms (**-7.25 ms** per sealing step).
- Prefill sealing (`N=8192, hd=128, Q4`): ~136.6 ms -> ~39.4 ms (**-97.2 ms** per 8K prefill).
