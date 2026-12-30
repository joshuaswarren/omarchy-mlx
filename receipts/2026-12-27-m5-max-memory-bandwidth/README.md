# M5 Max Vulkan streaming read: 563.65 GB/s (91.8% of 614 GB/s)

On 2026-12-27 the 40-core M5 Max GPU read a 512 MiB buffer at a median peak
of **563.65 GB/s** across five runs. [Apple rates this 128 GB configuration at
614 GB/s](https://support.apple.com/en-us/126318), so `100 × 563.65 / 614 = 91.8%`.
The 32-core model's 460 GB/s rating does not apply. [G04 result](result.json)

| Run | Peak read (GB/s) | Read / spec | Peak copy (GB/s) |
|---|---:|---:|---:|
| [1](m5-bandwidth-run1.csv) | 570.17 | 92.9% | 509.85 |
| [2](m5-bandwidth-run2.csv) | 557.58 | 90.8% | 434.36 |
| [3](m5-bandwidth-run3.csv) | 559.62 | 91.1% | 442.00 |
| [4](m5-bandwidth-run4.csv) | 563.95 | 91.8% | 449.56 |
| [5](m5-bandwidth-run5.csv) | 563.65 | 91.8% | 470.65 |
| **Median** | **563.65** | **91.8%** | **449.56** |

## What was timed

[`vkbw`](../../tools/vkbw/) times Vulkan compute dispatches by wall clock.
Each case warms up, then reports the median of five batches targeting 60 ms
apiece. For each process, take the highest `gbs_median` across read cases in
suites A and B. The winning configuration can change between runs. Copy is
separate and counts both bytes read and bytes written. GB means 10⁹ bytes.
These are useful GPU transfer rates, not memory-controller counters, model
throughput or CPU STREAM results.

All five processes opened and closed the device successfully. All 230 cases
(38 reads and 8 copies per run) passed checksum verification. The runs were
back to back under concurrent CPU load (initial one-minute load average 2.96).
Temperatures, firmware version and boot ID were not recorded.

## Reproduction

- Device: `Apple M5 Max (G17C B1)`, Vulkan `0x10005:0x6050`, API 1.4.370.
- Linux `7.3.0-k114c-ARCH-m5-3in1r2` aarch64, Borealis Mesa 27.0.0-devel `d3ab9bb2a0`.
- [Harness at 94962be75](https://github.com/joshuaswarren/omarchy-mlx/blob/94962be75c6c65373be44e612afe1d290f8cc4f8/tools/vkbw/m5_bandwidth.py).
  `make` built the probe in a temporary copy of `tools/vkbw`. The command was
  `python3 /tmp/m5vkbw/m5_bandwidth.py --runs 5 --out-dir /tmp/m5vkbw/results`.
  It dispatches `init.comp` and `membw.comp` directly, without MLX, ANE or model weights.

Equivalent commands from the repository root with the M5 Max at Vulkan index 0
(check `./vkbw --list` and adjust `DEVICE` if necessary):

```sh
cd tools/vkbw
make
./vkbw --list
DEVICE=0 REPS=5 VKBW_ARGS='--quick --sizes-mib 512' ./run.sh m5-bandwidth
```

`run.sh` summarizes each configuration separately. To reproduce the median
of per-run peaks from the archived CSVs, run **in this receipt directory**:

```sh
sha256sum -c SHA256SUMS
python3 - <<'PY'
import csv, json, statistics
from pathlib import Path

result = json.loads(Path('result.json').read_text())
peaks = []
for run in range(1, 6):
    with open(f'm5-bandwidth-run{run}.csv') as f:
        rows = list(csv.DictReader(line for line in f if not line.startswith('#')))
    assert len(rows) == 46 and all(r['check'] == 'ok' and r['size_mib'] == '512' for r in rows)
    peaks.append(max(float(r['gbs_median']) for r in rows if r['op'] == 'read'))
rate = statistics.median(peaks)
pct = round(100 * rate / result['theoretical_gbps'], 1)
assert (rate, pct) == (result['measured_gbps'], result['percent_of_spec'])
print(f'{rate:.2f} GB/s, {pct:.1f}% of spec')
PY
```
