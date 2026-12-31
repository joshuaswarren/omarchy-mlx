## Concurrent agent slots on one eGPU (shared prefix)

`provenance: mlx-omarchy 0.34.0.dev202612310124+diag.fcb8c01 mx=0.34.0.dev202612310124+diag.fcb8c01 verified=match harness=94a1a4f7 core.cpython-314-aarch64-linux-gnu.so=sha256:35309b964d781bcc libmlx.so=sha256:482c5082be47516b`

0: AMD Radeon RX 9070 (RADV GFX1201) (radv), qwen3, mlx-lm 0.31.3, 128 greedy tokens per slot, 696 prompt tokens per slot of which 655 served from the cache (cold wave: 0).

| Slots | Aggregate tok/s | vs 4 | Median slot tok/s | Worst slot tok/s | Slot share | TTFT s | Compute dispatches | Peak °C | Samples |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 4 | 70.06 | 1.000× | 19.44 | 19.44 | 1.000 | 0.773 | 76759, 76403, 76759 | 60.0 | 60 |
| 8 | 69.53 | 0.992× | 14.00 | 13.97 | 0.720 | 5.367 | 92424, 92424, 92424 | 68.0 | 121 |
| 16 | 86.20 | 1.230× | 8.95 | 8.93 | 0.460 | 9.495 | 96630, 96629, 96629 | 82.0 | 187 |

Peak eGPU temperature over the run: **82.0 °C** (pci:hwmon:max, sampled every 0.5 s).
