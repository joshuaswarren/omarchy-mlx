# M5 Max memory bandwidth: 563.6 GB/s = 91.8% of the 614 GB/s spec (vkbw, 512 MiB)

Date: 2026-12-27 (UTC).

- Host: `m5max` (Apple M5 Max, G17C B1, 128 GB, 40-core GPU; `MemTotal 127,854,240 kB`)
- Kernel: `Linux m5max 7.3.0-k114c-ARCH-m5-3in1r2 #5 SMP PREEMPT_DYNAMIC Thu Dec 10 09:47:15 CST 2026 aarch64 GNU/Linux`
- Vulkan device: `Apple M5 Max (G17C B1)` (integrated), vendor `0x10005` device `0x6050`
- Vulkan driver: `Borealis Mesa 27.0.0-devel (git-d3ab9bb2a0), Borealis`, API `1.4.370`
- Vulkan limits: subgroup default `32`, controllable `32..32`; max workgroup invocations `1024`; `storageBuffer16BitAccess` yes
- Spec: **614 GB/s** — Apple's MacBook Pro (16-inch, M5 Pro or M5 Max) tech specs list
  `614GB/s memory bandwidth` for the M5 Max 40-core GPU (the 32-core GPU is listed at
  `460GB/s`; this G17C part is the 40-core / 128 GB configuration).
  <https://support.apple.com/en-us/126319>
- Source commits: `94962be75c6c65373be44e612afe1d290f8cc4f8`
  (`tools/vkbw/m5_bandwidth.py`, `tests/test_m5_bandwidth.py`) on
  `4237afa9ea8d7b655adbea28b4096b72567d611e` (base; `tools/vkbw/vkbw.c` and its shaders
  are unchanged).
- Model and quantization hashes: none (no model; raw Vulkan compute streaming probe).

## Command

Run on the host from a temporary copy of `tools/vkbw` at `/tmp/m5vkbw` (built by
`make` there; the temporary directory was removed after the run):

```sh
python3 /tmp/m5vkbw/m5_bandwidth.py --runs 5 --out-dir /tmp/m5vkbw/results
```

The wrapper runs `vkbw --device <M5 index> --quick --sizes-mib 512 --csv ...`
five separate times. Each case is the median of 5 timed ~60 ms batches; the
512 MiB working set is outside the last-level cache. Every row's GPU checksum
was validated (`check=ok`, 46/46 rows per run) and every `gbs_median` was a
positive finite number. The script rejects a host whose Vulkan device name
does not contain `Apple M5 Max`; each of the five runs opened and closed its
Vulkan device successfully (exit code 0).

## Results

Peak per run is the highest valid streaming-read row in that run (read bytes /
wall time). `% of spec` divides by 614 GB/s.

| run | read peak GB/s | read % of spec | copy peak GB/s | copy % of spec |
|---|---:|---:|---:|---:|
| 1 | 570.17 | 92.9% | 509.85 | 83.0% |
| 2 | 557.58 | 90.8% | 434.36 | 70.7% |
| 3 | 559.62 | 91.1% | 442.00 | 72.0% |
| 4 | 563.95 | 91.8% | 449.56 | 73.2% |
| 5 | 563.65 | 91.8% | 470.65 | 76.7% |
| **median** | **563.65** | **91.8%** | **449.56** | **73.2%** |

- Read peak range across the five runs: **557.58–570.17 GB/s** (90.8–92.9% of spec);
  the fastest observed row was 570.17 GB/s (run 1, Suite A, 8-byte loads, workgroup
  128, subgroup default, 512 MiB, lane stride 8 B).
- Copy peak counts read+write useful bytes and ranges 434.36–509.85 GB/s
  (70.7–83.0% of spec).

Script output:

```text
device: Apple M5 Max (G17C B1) (integrated)
driver: Borealis Mesa 27.0.0-devel (git-d3ab9bb2a0), Borealis | api 1.4.370
spec: 614 GB/s (Apple M5 Max)
read peak: 563.6 GB/s = 91.8% of spec [median of 5 runs, range 557.6-570.2; best: suite A, read, load 8 B, workgroup 128, subgroup default, 512 MiB, lane stride 8 B]
copy peak: 449.6 GB/s = 73.2% of spec [read+write bytes, suite A, copy, load 8 B, workgroup 128, subgroup default, 512 MiB, lane stride 8 B]
```

## Timing and thermal procedure

Five independent vkbw processes back to back on the same boot, same driver and
same idle Windows/desktop session; `vkbw` warms clocks inside each case before
its five timed batches. The host was **not quiescent**: `uptime` at run start
reported load average `2.96 2.75 2.95` with 8 users and a desktop session
(`darkhorse` at ~59% of one CPU core), so the measured figures are under
concurrent CPU load and are lower bounds for a quiet machine. No temperature
telemetry was sampled; ambient conditions were not instrumented.

Backend dispatch trace: not applicable — this is a raw Vulkan compute dispatch
(`vkbw`'s `membw.comp`/`init.comp`), not an MLX model graph.

The five CSV files in this directory are the raw per-run `vkbw` output, one
per process; `m5-bandwidth-run1.csv` through `m5-bandwidth-run5.csv`.
