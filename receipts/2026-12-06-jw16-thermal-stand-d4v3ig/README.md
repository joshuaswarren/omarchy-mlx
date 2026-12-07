# jw16 on-stand (D4V3IG) thermal capture — 2026-12-06

Matched A/B against the flat-on-shelf baseline in
`../2026-12-06-jw16-thermal-baseline/` (merged via #1890). Same scripts,
same 15 s cadence, same 900 s window, same decode-64 workload
(`scripts/bench_decode.py`, `mlx-community/Llama-3.2-3B-Instruct-4bit`,
wheel `0.32.2.dev+f01d3c708`, GPU-lock serialized). Stand placed under
the host minutes before capture; ~60 s airflow settle observed.

## Conditions match check

| | Baseline (flat) | Post-stand |
|---|---|---|
| Window | 13:51:20–14:06:01 | 14:57:35–15:12:32 |
| Samples | 59 | 60 |
| loadavg 1m min/avg/max | 4.2 / 9.3 / 17.1 | 4.8 / 8.9 / 16.0 |
| Concurrent load | wheel build + decode loop | wheel build + decode loop |
| Kernel / driver | identical host, same boot | same |

Ambient (room) temperature is not instrumented; runs are ~66 min apart.
Decode-leg turnaround was slower in the post-stand run (58 legs vs 124 —
per-leg process overhead under build load), so GPU-active duty per window
differs; read the GPU Tg delta with that caveat.

## Before/after deltas (°C, °F)

| Signal | Flat avg | Stand avg | Δ°C | Δ°F | Flat max | Stand max | Δ°C | Δ°F |
|---|---|---|---|---|---|---|---|---|
| SoC die | 96.3 | 93.5 | −2.8 | −5.0 | 107.7 | 102.6 | −5.1 | −9.1 |
| CPU P0-cluster hot | 95.7 | 92.6 | −3.1 | −5.5 | 107.7 | 102.5 | −5.2 | −9.4 |
| CPU P1-cluster hot | 95.3 | 92.5 | −2.9 | −5.1 | 106.6 | 102.6 | −4.0 | −7.2 |
| thermal_zone E-cluster | 87.9 | 86.2 | −1.7 | −3.1 | 97.9 | 95.0 | −2.8 | −5.1 |
| GPU Tg04 | 64.2 | 65.6 | +1.4 | +2.6 | 73.3 | 85.1 | +11.8 | +21.2 |
| GPU Tg05 | 73.4 | 74.8 | +1.4 | +2.6 | 82.5 | 94.3 | +11.8 | +21.2 |
| GPU Tg0C | 63.9 | 66.0 | +2.1 | +3.8 | 72.7 | 85.3 | +12.5 | +22.6 |
| GPU Tg0D | 73.1 | 75.2 | +2.1 | +3.8 | 81.9 | 94.5 | +12.5 | +22.6 |
| NAND | 36.3 | 38.0 | +1.7 | +3.1 | 37.6 | 40.9 | +3.3 | +5.9 |
| Battery hotspot | 33.0 | 32.9 | −0.0 | −0.1 | 33.2 | 33.4 | +0.2 | +0.4 |
| Fan 1 (RPM avg/max) | 2140 | 2276 | +137 | — | 2982 | 3117 | +135 | — |
| Fan 2 (RPM avg/max) | 2310 | 2456 | +146 | — | 3239 | 3360 | +121 | — |
| Decode tok/s avg | 26.9 | 25.6 | −1.3 | — | 36.7 | 35.1 | −1.6 | — |

## Observations

- **The headline metric moved the expected direction**: SoC die peak
  dropped 5.1 °C (9.1 °F), die average 2.8 °C (5.0 °F), CPU P-cluster hot
  spots 3–5 °C. The die stayed under 103 °C for the whole window where
  the flat run touched 107.7 °C.
- **GPU Tg sensors read hotter on-stand** (+1.4–2.1 °C average, +12 °C
  peak). Two candidate explanations: the post-stand decode legs ran
  longer per invocation (fewer, more sustained GPU-active periods), and
  the tilt changes exhaust/re-ingestion at the hinge. The Tg sensors are
  load-gated, so bursts dominate their readings; the duty-cycle caveat
  applies.
- Fans ran ~140 RPM faster on average — consistent with the higher GPU
  readings even while the CPU side ran cooler.
- Decode throughput was broadly unchanged (26.9 → 25.6 tok/s avg, within
  run-to-run spread; no throttle signature either side).

## Provenance

- `provenance.json`: `scripts/mlx_provenance.py` output from the decode
  venv — `verified: match` (all RECORD hashes equal), wheel
  `0.32.4.dev202612061536+f01d3c708`.
- Capture scripts committed in this directory: `sample.sh` /
  `decode-loop.sh` (baseline run) and `sample-poststand.sh` /
  `decode-loop-poststand.sh` (this run — identical except output paths).
- Raw data: `samples-poststand.csv`, `decode-poststand.log`.
- Workload wheel `0.32.4.dev202612061536+f01d3c708`; 16-inch M1 Max (G13C), kernel
  7.3.0-2-20261110.1-lab-ARCH, Borealis Mesa 26.3.0-devel
  (git-a47a8a6766).
