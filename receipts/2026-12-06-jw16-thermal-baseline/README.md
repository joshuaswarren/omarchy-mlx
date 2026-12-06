# jw16 flat-on-shelf thermal baseline — 2026-12-06

15-minute thermal capture for the #9621 cooling-stand article series:
flat-on-shelf (no stand), read-only sensor sampling at 15 s cadence while
the host carried its normal lane workload plus a sustained decode loop.

## Environment

- Host: 16-inch MacBook Pro, Apple M1 Max (G13C C0)
- Kernel: 7.3.0-2-20261110.1-lab-ARCH
- GPU driver: Borealis, Mesa 26.3.0-devel (git-a47a8a6766),
  `mesa-aurora 1:26.3.0_devel.20261201.234660.a47a8a6766b-1`
- Decode workload: `scripts/bench_decode.py`,
  `mlx-community/Llama-3.2-3B-Instruct-4bit` (64-token legs, GPU-lock
  serialized), wheel `0.32.2.dev+f01d3c708`
- Other load during the window: a wheel build (ninja/glslc) on another
  lane — loadavg stayed 3.8–17.1
- Sensors: `/sys/class/hwmon/hwmon7` (`macsmc_hwmon`, SoC die + CPU
  P0/P1-cluster + GPU Tg + NAND + battery + fan tachs);
  `/sys/class/hwmon/hwmon14` (`xe`, the eGPU — logged separately, not the
  AGX); `thermal_zone0–11` for the zone view. Sampling: read-only hwmon
  reads, nothing written, nothing interrupted. GPU lock use matched the
  existing queue convention (`/tmp/m1-gpu.lock`).

## Window

`13:51:20 → 14:06:01` (59 samples, 15 s cadence). Raw data: `samples.csv`,
per-leg decode log: `decode.log`.

## Results

| Signal | Min | Avg | Max |
|---|---|---|---|
| SoC die temperature (°C) | 82.8 | 96.3 | 107.7 |
| CPU P0-cluster hottest core (°C) | 80.7 | 95.7 | 107.7 |
| CPU P1-cluster hottest core (°C) | 81.9 | 95.3 | 106.6 |
| thermal_zone E-cluster (°C) | 77.6 | 87.9 | 97.9 |
| GPU Tg04 / Tg0C (°C) | 58.2 | 63.9–64.2 | 73.3 |
| GPU Tg05 / Tg0D (°C) | 67.4 | 73.1–73.4 | 82.5 |
| NAND (°C) | 34.8 | 36.3 | 37.6 |
| Battery hotspot (°C) | 32.8 | 33.0 | 33.2 |
| Fan 1 (RPM) | 1497 | 2140 | 2982 |
| Fan 2 (RPM) | 1609 | 2310 | 3239 |
| loadavg 1m | 4.2 | 9.3 | 17.1 |
| Decode tok/s (n=124 legs) | 14.61 | 26.93 | 36.71 |
| eGPU package (°C) | 26.0 | 27.2 | 43.0 |

GPU Tg sensors report "No data available" while the AGX is parked; the
first ~3 min of the window predate sustained GPU activity (12 NA
samples). All four Tg sensors woke once decode began.

## Observations

- Flat on the shelf, sustained mixed load drives the SoC die past 100 °C
  (peak 107.7 °C on the P-cluster hot spot) within ~12 minutes. The
  thermal ceiling on this silicon is in that neighborhood; the last
  samples show the curve still rising at window end.
- Fan response is real but lagging the die: fans peaked at ~3.0/3.2 kRPM
  (from a ~1.5/1.6 kRPM floor) only after the die crossed ~95 °C, and
  were still climbing when sampling stopped.
- GPU silicon stays well below the CPU clusters under pure decode
  (~73–82 °C on the Tg05/Tg0D pair) — the CPU-side build load, not the
  GPU, is the heat source in this window.
- Decode held ~27 tok/s average across 124 serialized legs; the low legs
  (14.6) are lock-contention with the build, not thermal throttle — no
  sustained tok/s decline within the window even at 100 °C+ die.
- The eGPU (separate chassis) stayed at 27 °C ± its own fan's idle
  pulses — useful contrast: the laptop chassis absorbs all the heat.

## Provenance

- Source commit (workload wheel): `f01d3c708` (PR #1871 head at capture
  time); lane host 16" M1 Max G13C.
- Exact commands and scripts are preserved in the capture directory
  (`sample.sh`, `decode-loop.sh` equivalents are inline in the CSV
  header / decode.log).
