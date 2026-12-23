# Receipt: G15G Round 2 calibration — 8000 already optimal; 7.64 GiB device-heap ceiling

Date: 2026-12-12. Hardware: Apple M3 (`Apple M3 (G15G C0)`), Linux aarch64,
Borealis driver. Host is a lab placeholder; all bench legs ran
one-at-a-time on a leased box.

## Claims

1. `prefill_budget` dose sweep on the G15G row peaks at `25000` for
   **+2.3%** prefill on the 1691-token prompt — under the +3% admission
   bar. The `{"G15G", 8000}` row stands unchanged.
2. `moe_decode_budget` (nvfp4 MoE) is **physically unbenchable** on this
   box: `mlx-community/Inkling-2-Mini-4bit` needs ~17.3 GB resident but
   the device exposes a **single 7.64 GiB DEVICE_LOCAL heap** with a
   ~5.17–5.43 GiB dynamic budget. Both memory types are DEVICE_LOCAL, so
   the allocator's UMA host-visible overflow fallback cannot fire (see
   `overlay/mlx/backend/omarchy/allocator.cpp`, `device_local_activations.h`).
   Stopping the GUI session (greetd + seat0) raised the budget only
   5.17 → 5.43 GiB — the cap is driver-level, not contention.
3. `moe_q4_decode_budget` (affine q4 MoE): no fitting model exists.
   `Qwen1.5-MoE-A2.7B-Chat-4bit` (~7.4–8 GB packed) exceeds the heap;
   mlx-community carries no smaller affine-q4 MoE (OLMoE, granite-a400m,
   JetMoE, MiniCPM-MoE, 3-bit Qwen1.5 all absent; the community
   `Qwen3-MOE-4x0.6B-2.4B` merge is malformed — extra `lm_head.scales`;
   `katuni4ka tiny-random-qwen1.5-moe` is bitsandbytes, not MLX).
   A kernel-level `mx.gather_qmm` microbench at Qwen1.5-MoE decode dims
   (E=60, D=2048, I=1408, top-4, 24 layers, 2 gathers/layer, ~270 ms/step)
   sweeps `MLX_OMARCHY_BATCH_WORK` 20000–160000 **flat within ±1%**.
4. Env-knob screen (96-token decode): `MLX_OMARCHY_DEFER_TOKENS=1`
   +1.1% (single-leg noise band), `MLX_OMARCHY_QMV_BATCH8_WIDE=1` flat —
   single-token decode does not reach the batch path. All ids digests
   identical.
5. recur32 mode-1 stays opt-in on G15G: the pp2048 greedy-parity failure
   documented in #2169 stands.

## Provenance

- Wheel: `mlx_omarchy-0.32.4.dev202612112136+5caa93e7ca`, libmlx.so
  sha256 `04c9b582a22c834b…`. Unmodified main at `5caa93e7c`.
- Harness: `scripts/bench_decode.py` + w80 kit harness, `mlx-lm 0.31.3`
  patched, greedy `--temp 0`, fresh process per leg.
- Model: `SiddhJagani/Qwen3.8-2B-mlx-4Bit` snapshot
  `0867d98bfb174b042d88461c0e7c97b86b34b381` (4-bit g64).
- `vulkaninfo --summary` for heap layout; `mx.gather_qmm` microbench
  for the MoE-kernel sweep.

## Interleaved dose sweep — Qwen3.8-2B, 1691-token prompt, 32 gen tokens

| dose | base prefill tps | dose prefill tps | delta |
|---|---|---|---|
| 15000 | 259.4 | 263.7 | +1.7% |
| 25000 | 259.2 | 265.1 | +2.3% |
| 40000 | 259.0 | 260.7 | +0.7% |
| 60000 | 259.2 | 260.9 | +0.6% |

Decode ~17.8–18.0 tok/s flat; `ids_sha256_16` `d058effd` on every leg.

## gather_qmm microbench dose sweep (ms/step, 3 reps interleaved base/dose)

| dose | base (rep1–2 med) | dose (rep1–2 med) |
|---|---|---|
| 20000 | 273.5 | 272.9 |
| 40000 | 273.7 | 269.4 |
| 60000 | 273.5 | 269.2 |
| 80000 | 272.6 | 272.7 |
| 120000 | 274.0 | 272.2 |
| 160000 | 275.5 | 274.0 |

rep0 legs carry compile warm-up (~+5 ms); steady-state dose-vs-base
difference ≤ ~1.5%, inside the rep spread.

## vulkaninfo heap layout

```
memoryHeaps[0]: size 7.64 GiB, DEVICE_LOCAL — sole heap
memoryTypes: both DEVICE_LOCAL; budget ~5.17 GiB (5.43 GiB with GUI dead)
```

## Consequence for future lanes

Any model whose resident weights exceed ~5.4 GiB cannot load on this
box regardless of free host RAM. MoE budget calibration needs either a
device with a larger heap, a ≤5 GiB-resident affine-q4 MoE (none exists
on mlx-community today), or kernel-level evidence like the microbench
above.
