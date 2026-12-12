# G13G (13-inch M1) moe_q4_decode_budget=60000 — synthetic gather_qmm calibration

- Host: MacLab naeems-m1-air (Apple M1, 8 GB), kernel 7.3.0-11-1-ARCH
- GPU: Apple M1 (G13G B1), Borealis Mesa 26.3.0-devel (git-a47a8a6766)
- Wheel: mlx_omarchy-0.32.4.dev202612120109+f7c556d0e (release)
- Vulkan heap: one DEVICE_LOCAL heap, 3.65 GiB (3920625664 B)
- Row before: `{"G13G", 35000, 20000}` — moe_q4_decode inherited budget (35000)
- Harness: gather_sweep.py — synthetic MoE-layer chain, fresh process per
  leg, MLX_OMARCHY_BATCH_WORK env-proxy dose. 24 layers x 3 gather_qmm
  (gate+up+down), E=60 top-8, D=2048 I=1408, affine q4 g64 — Qwen1.5-MoE
  dispatch shape (72 gathers per step).

## Result

Dose sweep (interleaved base/dose, fresh process per leg):

| dose | med ms/step | vs base |
|------|-------------|---------|
| 20000  | 47.58 | +6.6% (slower) |
| 60000  | 42.06 | -5.8% |
| 80000  | 43.78 | -2.0% |
| 120000 | 43.57 | -2.4% |
| base (inherited 35000) | 44.66 | |

Confirmation (dedicated 8-pair interleaved ABBA, idle box):
60000 med 42.045 (range 42.0-42.1) vs base 44.621 (44.5-44.9) — zero
overlap on all 16 legs, -5.77%.

## Caveat

No affine-Q4 MoE fits this board's 3.65 GiB heap (Qwen1.5-MoE-4bit is
~7.4 GB packed), so unlike the real-model calibrations on G15S/G16G/G16S
this row rests on the synthetic chain. The mechanism is the same
one the field exists for — gather-flagged batch aggregation vs the dense
budget — and the dose curve has the expected shape (over-split penalty
at 20000, plateau loss at 80000+). If a real affine-Q4 MoE under
~3.4 GB ever lands on mlx-community the row should be re-measured.

moe_decode_budget stays unmeasured: Inkling-2-Mini-4bit (17.3 GB) cannot
fit an 8 GB part (same wall as G15G/G16G).
