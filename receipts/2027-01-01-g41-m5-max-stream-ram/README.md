# G41 M5 Max Linux STREAM 5.10 RAM benchmark receipt (2027-01-01)

Measured on an Apple M5 Max (`apple,k114c`, `apple,t6050`, 18 CPU cores, 128 GB
unified memory) running Linux `7.3.0-k114c-ARCH-m5-3in1r2` (`aarch64`) using
the exact pinned Mac Lab `bench-4` (`v0.2.0-rc.24`) STREAM 5.10 binary.

## Identity and provenance

- **Date (UTC):** `2027-01-01`
- **Host:** `m5_max` (placeholder; Apple M5 Max, board `apple,k114c`, SoC `apple,t6050`, 18 CPU cores)
- **Kernel:** `Linux 7.3.0-k114c-ARCH-m5-3in1r2 aarch64`
- **Source commit:** `d809b99670e2e8259fe260ca02a6eb28b25e8665` (`origin/main`)
- **Mac Lab revision:** `a4dad465fb9ff4572f5d8586186ed2598dfa86dd` (`sets/bench-4.json` SHA-256 `7beba43b91374fd04239ec2b9229ae7cfc1e7ffddaea0963482506f8226d53dd`, `bench.py` SHA-256 `95d81ee056bf244d9b1912454574bffd77224969f55e707db91720e4fd16bc6d`)
- **STREAM 5.10 artifact (`v0.2.0-rc.24`):**
  - Tarball (`bench-stream-linux-arm64.tar.gz`): SHA-256 `6694dd83d7c27b9e8fcbdd4a250a4a39f4435f7b2e4995fc3e7efc85ab977b84`
  - Binary (`bench-stream/bin/stream`): SHA-256 `494e92b2543c5c9887e3c8f5381945cfe03824673e49709d9f82a123ef7b1568`
  - Build flags (`BUILD.json`): `Ubuntu clang version 18.1.3 (1ubuntu1)`, `-O2 -DSTREAM_ARRAY_SIZE=67108864` (512.0 MiB per array, 1536.0 MiB total, single-threaded — linked only against `libc.so.6`, no OpenMP runtime)
- **Installed MLX provenance:**
  `mlx-omarchy 0.32.4.dev202612031906+9a89fad90`, `verified=match`, `core.cpython-314-aarch64-linux-gnu.so=sha256:394de24066e5d6d7`, `libmlx.so=sha256:8b9cf42841721799` (STREAM is a CPU/RAM benchmark and does not invoke MLX or Vulkan).

## Measured M5 Max Linux STREAM 5.10 results

Five consecutive runs of the pinned `bench-stream/bin/stream` binary invoked
with `OMP_NUM_THREADS=18` and `50331648` (Mac Lab `stream_elements(host)` for
`largest_cache=100663296` bytes; binary uses compiled `STREAM_ARRAY_SIZE=67108864`),
parsed with Mac Lab's `parse_stream(stdout, kernel)` (decimal `GB/s`,
`10^9 B/s`, matching Mac Lab `bench.py`):

| Run | Elapsed (s) | STREAM Copy (GB/s) | STREAM Triad (GB/s) | Validation |
|---:|---:|---:|---:|---|
| 1 | 0.623 | 119.583 | 121.952 | `Solution Validates: avg error less than 1.000000e-13 on all three arrays` |
| 2 | 0.636 | 119.437 | 122.248 | `Solution Validates: avg error less than 1.000000e-13 on all three arrays` |
| 3 | 0.637 | 117.646 | 121.199 | `Solution Validates: avg error less than 1.000000e-13 on all three arrays` |
| 4 | 0.645 | 119.879 | 121.897 | `Solution Validates: avg error less than 1.000000e-13 on all three arrays` |
| 5 | 0.639 | 118.750 | 119.250 | `Solution Validates: avg error less than 1.000000e-13 on all three arrays` |
| **Median** | **0.637** | **119.437** | **121.897** | **5/5 validated** |
| **Range (min–max)** | 0.623–0.645 | 117.646–119.879 | 119.250–122.248 | — |

Raw machine-readable data: [`stream-runs.json`](stream-runs.json).

## Grading against the 98.8% macOS baseline

Target from `docs/parity-benchmark-runbooks.md` (M4 chart floor): **98.8%** of
paired M5 Max macOS 27.2.1 throughput for each kernel independently (Copy AND
Triad).

- `FAIL STREAM Copy: M5 Max Linux 119.437 GB/s (median of 5; non-exclusive session) — ungraded against 98.8% macOS baseline (no paired M5 Max macOS 27.2.1 Copy capture available on this Linux boot; would pass macOS Copy <= 120.887 GB/s)`
- `FAIL STREAM Triad: M5 Max Linux 121.897 GB/s (median of 5; non-exclusive session) — ungraded against 98.8% macOS baseline (no paired M5 Max macOS 27.2.1 Triad capture available on this Linux boot; would pass macOS Triad <= 123.377 GB/s)`

No macOS baseline was fabricated, and the machine was not rebooted out of
Linux. Once a paired M5 Max macOS 27.2.1 runbook capture and an exclusive
Linux runbook capture are collected under one `BASE`, run:

```sh
python3 benchmarks/par-m5/stream.py grade "$BASE"
```

The hosted CI job `stream-ram-receipt-gate` in `.github/workflows/par-m5.yml`
verifies `stream.py grade` continuously against the synthetic 98.8% boundary
fixture `benchmarks/par-m5/fixtures/g41-m5-stream-ram/`.

## Host conditions and runbook preflight

`python3 benchmarks/par-m5/stream.py capture "$BASE"` cleanly refused on this
live desktop session without modifying any system settings:

```text
stream.py: error: machine is not idle
```

Observed conditions before (`19:50:12 UTC`) and after (`19:50:18 UTC`) the five
runs (no display, backlight, or power settings changed):

- Load average: `[3.51, 4.60, 5.03]` -> `[3.31, 4.54, 5.01]`
- CPU busy: `5.98%` -> `10.81%` (runbook requires `<= 5%`)
- CPU temperature sensor (`lab.cpu_temp`): `104.171 C` -> `104.171 C`
- Internal panel backlight: `200/1000` (runbook requires `500/1000`)
- Displays enabled: 1 internal (`eDP`), 1 external (`DP`) (runbook requires internal display only)
- Power: AC online (`1`), battery `Charging` at `46%`, power profile `performance` (runbook requires settled battery and `balanced`)

## Reproduction

```sh
BASE=$(mktemp -d /var/tmp/g41-stream.XXXXXXXX)
python3 benchmarks/par-m5/stream.py prepare "$BASE"
tar -xzf "$BASE/artifacts/6694dd83d7c27b9e8fcbdd4a250a4a39f4435f7b2e4995fc3e7efc85ab977b84" -C "$BASE"
OMP_NUM_THREADS=18 "$BASE/bench-stream/bin/stream" 50331648
```
