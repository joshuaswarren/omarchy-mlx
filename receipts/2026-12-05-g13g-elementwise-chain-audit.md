# G13G-class M1 Max elementwise chain audit (R65)

Date: 2026-12-05. Host: jwm1 (the 16-inch M1 Max lab unit, G13C-class,
62 GB unified memory). Wheel: the system omarchy-mlx venv
(`/usr/lib/omarchy-mlx/venv`), `mlx.core.__file__` verified.

Shape: 512K rows x 128 dims bf16 (128 MB per tensor), 20 iters per op,
`mx.eval` per iteration.

## Per-op (vs ~400 GB/s LPDDR5 peak)

| Op | GB/s | % of peak |
|---|---:|---:|
| add x+y (r2w1) | 52.7 | 13.2% |
| mul x*y (r2w1) | 51.4 | 12.8% |
| silu x (r1w1) | 53.3 | 13.3% |
| rms-norm x per-row (r1w1) | 7.6 | **1.9%** |
| composite chain (add->mul->silu->rms) | 19.8 | **5.0%** |

## Findings

1. Pure elementwise runs at ~13% of the LPDDR5 peak even at 128 MB ops -
   dispatch/launch-bound on Borealis, not bandwidth-bound.
2. The per-row RMS reduction is the chain's bottleneck at 1.9% of peak -
   the row-wise reduction path is the slow link by an order of magnitude.
3. The composite chain (add -> mul -> silu -> rms) lands at 5.0% - the
   reduction drags the whole chain below one-fifth of the pure
   elementwise rate.

Same script: 512Kx128 bf16, per-iteration eval, sequential arms, host
idle. The numbers are wall-clock A/B comparisons only; no dispatch-level
mechanism is claimed (no diagnostics wheel on this host).
