# 2B per-op census, snapshot 0867d98b

The 16-inch M1 Max ran this log on 2026-12-07 under Linux on the Apple GPU.

Model: [SiddhJagani/Qwen3.8-2B-mlx-4Bit](https://huggingface.co/SiddhJagani/Qwen3.8-2B-mlx-4Bit) at snapshot `0867d98bfb174b042d88461c0e7c97b86b34b381`.

Shapes: prompt lengths 512 and 2048. Those are the v0.7.1 parity lengths. Each run measured 32 tokens with compile off. The steady window is 28 tokens. Timing mode is `dt1`.

| Prompt tokens | tok/s | Wall median ms | GPU median ms | Dispatches per token |
|---:|---:|---:|---:|---:|
| 512 | 75.66 | 12.497 | 11.435 | 308 |
| 2048 | 77.54 | 11.817 | 11.744 | 308 |

The five largest GPU-time kernels on the 512-token prompt:

| Kernel | GPU ms | Dispatches |
|---|---:|---:|
| QmmVecQ4ResNormBF16R2S8W2VecFast | 56.862 | 1344 |
| QmmVecQ4SwigluBF16R1S8W2 | 50.216 | 672 |
| GatedDeltaDecodeBF16PfWide | 31.641 | 504 |
| QmmVecQ4MultiSubgroupBF16R2S15W2UpfrontFast4M | 29.149 | 504 |
| QmmVecQ4WordSubgroupBF16R2S16W2FastMidsbB1 | 28.133 | 28 |

`analysis-512.json` and `analysis-2048.json` are the per-op logs.

`shaders/` holds the three largest unique compute shader dumps from `AGX_MESA_DEBUG=shaders`. The run wrote 39 unique blocks. `shaders/index.tsv` lists every block by size and source hash.
