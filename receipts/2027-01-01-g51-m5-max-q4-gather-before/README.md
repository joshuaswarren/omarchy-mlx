# G51 Before Receipt: Aurora Vulkan Q4 Gather on Apple M5 Max (G17C B1) (451.93 tok/s)

- **Date:** 2027-01-01T19:37:22+00:00
- **Goal:** `G51` (`role: before`)
- **Source commit:** `d809b99670e2e8259fe260ca02a6eb28b25e8665`
- **Reference target:** `Apple M5 Max (G17C B1)` (vendor `0x10005`, device `0x6050`, API `1.4.370`)
- **Driver:** `Borealis` — `Mesa 27.0.0-devel (git-d3ab9bb2a0), Borealis`
- **Kernel:** `Linux 7.3.0-k114c-ARCH-m5-3in1r2 #5 SMP PREEMPT_DYNAMIC Thu Dec 10 09:47:15 CST 2026 aarch64`
- **Provenance:** `provenance: mlx-omarchy 0.32.4.dev202612031906+9a89fad90 mx=0.32.4.dev202612031906+9a89fad90 verified=match harness=d809b9967-dirty core.cpython-314-aarch64-linux-gnu.so=sha256:394de24066e5d6d7 libmlx.so=sha256:8b9cf42841721799` (`verified=match`)
- **Workload:** `mx.gather_qmm(..., bits=4, group_size=64, transpose=True)` (bfloat16), `E=256`, `top_k=8`, `hidden=2048`, `intermediate=512`, `40` layers/token across `8` cold banks (`542.23 MiB/token`), `64` tokens x `5` reps (warmup `8`).

## Headline Before Throughput

| Rep | Tokens | Elapsed (s) | Tokens/sec | Output SHA-256 (16) |
|---:|---:|---:|---:|---|
| 1 | 64 | 0.1491 | **429.19** | `90ffed0af73fee2e` |
| 2 | 64 | 0.1424 | **449.53** | `90ffed0af73fee2e` |
| 3 | 64 | 0.1364 | **469.18** | `90ffed0af73fee2e` |
| 4 | 64 | 0.1416 | **451.93** | `90ffed0af73fee2e` |
| 5 | 64 | 0.1366 | **468.55** | `90ffed0af73fee2e` |
| **Median** | 64 | — | **451.93** | `90ffed0af73fee2e` |

Range: min `429.19` / p10 `429.19` / median **`451.93`** / p90 `469.18` / max `469.18` tok/s.

## Per-Projection Q4 Gather Breakdown

| Projection | Shape (K -> N, top_k) | Median (us/call) | p10–p90 (us) | Eff. BW (GB/s) | Output SHA-256 (16) |
|---|---|---:|---:|---:|---|
| `gate_up` | `2048 -> 512`, `top_k=8` | 20.70 | 19.09–21.35 | 228.50 | `d18bf82af604e447` |
| `down` | `512 -> 2048`, `top_k=8` | 19.77 | 19.37–20.65 | 240.44 | `8969a2c93a5a0afa` |

## Dispatch Trace, Numerics, and Device Reopen

- **Dispatched Q4 gather kernels:** `{"GatherQmmQ4W2R4S8BF16": {"down": 1, "gate_up": 1}}` (total Q4 gather dispatches in probe: `2`, see [`dispatch-trace.txt`](dispatch-trace.txt)).
- **Numerical parity:** bit-exact across all replicates (`True`), max abs diff vs FP32 `mx.dequantize` reference: `0.00842404` (gate/up `0.00842404`, down `0.00493479`).
- **Thermal / timing context:** loadavg before `[5.174, 5.052, 5.494]` -> after `[5.174, 5.052, 5.494]`, `agx_stats` `busy_ns` delta `181360000`.
- **Vulkan device reopen:** `ok=True` (`Device(gpu, 0)`).

## Reproduction & CI Verification

```sh
VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/aurora_icd.aarch64.json MLX_OMARCHY_FOREIGN_ICD=/usr/share/vulkan/icd.d/aurora_icd.aarch64.json /usr/lib/omarchy-mlx/venv/bin/python scripts/bench_q4_gather.py --experts 256 --top-k 8 --hidden 2048 --intermediate 512 --layers 40 --banks 8 --group-size 64 --tokens 64 --warmup 8 --reps 5 --dtype bfloat16
```

Validate this receipt offline (what `.github/workflows/g51-q4-gather-bench.yml` runs):

```sh
python3 scripts/ci/g51_q4_gather_receipt.py validate receipts/2027-01-01-g51-m5-max-q4-gather-before
```
