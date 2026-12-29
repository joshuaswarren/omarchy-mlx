# M5 Max memory bandwidth — MLX streaming GB/s and % of spec

Date: 2026-12-29 (UTC). Host: m5max placeholder (Apple MacBook Pro 14-inch
PROLED XDR, M5 Max, 2026; T6050 / Mac17,11; 128 GB unified memory).

## Spec

614 GB/s. Apple sells the 128 GB M5 Max only with the 40-core GPU, and that
part is 614 GB/s ([specs](https://www.apple.com/macbook-pro/proled-xdr-display/specs/));
460 GB/s is the 32-core part. The goal text named 273 GB/s; that figure is the
DGX Spark (GB10). The script takes the spec as a parameter (`--spec-gbs
614,273`) and prints the percentage against each, so the dispatched figure is
answered and the chip's own spec is the headline.

## Script

`scripts/bench_memory_bandwidth.py` (this commit). Four streaming shapes on
`mx.gpu` (and on `mx.cpu` with `--device cpu`), each over a 1 GiB operand
(`--gib`), far larger than any cache, so every byte comes from or goes to
memory. N is the operand size:

| op | work | bytes per pass |
|---|---|---|
| copy | `out = src` | 2N (read N, write N) |
| triad | `out = a + b` | 3N (read 2N, write N) |
| read | `out = sum(src)` | N |
| fill | `out = full(N, 1.0)` | N |

GB/s = bytes moved / median wall time over `--passes` timed passes (default
10) after `--warmup` untimed passes (default 3); 1 GB = 1e9 bytes; each pass
ends in `mx.eval`, so the work is complete when the clock stops. Every op's
output is checked before its time is reported (copy: destination equals
source; triad: every element 2.0; read: the sum equals the element count
within 1e-4; fill: every element 1.0), so a skipped or wrong kernel cannot
produce a number. A row whose slowest pass is more than 1.25x its fastest is
marked `UNSTABLE`; a row that fails its check is `BAD` and leaves the peak.

The MLX provenance line (`scripts/mlx_provenance.py`: the loaded `libmlx.so`
and extension hashes against the installed wheel's RECORD, plus the harness
commit) is printed with the numbers, and the run exits 3 unless
`verified=match`. The loader-visible Vulkan devices (`vulkaninfo --summary`),
the ICD list, `/proc/device-tree/model`, physical memory, the `MLX_*`/`VK_*`
environment, the load average and the hottest hwmon sensor before and after
are printed and written to `--json`.

`--self-test` needs no mlx: it proves the byte accounting, the statistics,
the percentage formatting, the memory refusal and the timed loop against a
fake array module with a scripted clock (23 checks). `tests/test_bench_memory_bandwidth.py`
(29 tests, no mlx) covers each contract.

## Environment (read-only, 2026-12-29 05:12Z to 05:18Z)

- kernel `7.3.0-k114c-ARCH-m5-3in1r2` #5 SMP PREEMPT_DYNAMIC, built
  2026-12-10 09:47:15 CST with gcc 16.1.1; boot id
  `44168e72-d483-48e9-8851-e92c63638556`; uptime 5 days 14 h.
- cmdline `console=tty0 pd_ignore_unused clk_ignore_unused no_console_suspend
  nvme_apple.flush_interval=0 arm64.nowfxt kvm-arm.wfi_trap_policy=trap
  m5.root=/dev/nvme0n1p5 loglevel=3 idle=nop arm64.nowfxt`.
- GPU driver: `aurora`, built into the kernel (no
  `/sys/module/aurora/srcversion` on this build; the kernel release is the pin).
- Mesa / Vulkan: `mesa-aurora` and `vulkan-aurora`
  `1:27.0.0_devel.20261220.243657.d3ab9bb2a08`; ICD
  `/usr/share/vulkan/icd.d/aurora_icd.aarch64.json` ->
  `/usr/lib/libvulkan_aurora.so`, api_version 1.4.370; `vulkan-headers` and
  `vulkan-icd-loader` 1.4.370.0; `lvp` and `virtio` ICDs also installed.
- MLX: `omarchy-mlx 0.7.56-1`, `omarchy-mlx-vulkan 0.7.56-1` (dist
  `mlx-omarchy`); Python 3.14.10.
- OS: Arch Linux ARM (Omarchy); root 1.3 T, 80 G free.
- CPUs 0-17 online; `scaling_governor` `performance` on cpu0 and cpu8.
- hwmon exposes `nvme` and `macsmc_battery` only: there is no SoC
  temperature zone in hwmon on this kernel, so the script's thermal line covers
  those two sensors.
- State at read time: display manager active; Hyprland, quickshell, a ChatGPT
  app and ffmpeg running; load average 5.37 falling to 1.23 over the read.
  The GPU was shared with the desktop.

## Result

Not measured in this receipt. The environment above is the read-only record
taken before the run. The run command, from a checkout of this commit on the
host, under the host's GPU lock, for both specs:

```
python3 scripts/bench_memory_bandwidth.py --lock /tmp/m5-gpu.lock \
    --spec-gbs 614,273 --json m5max-membw.json
```

`--quick` (0.25 GiB, 1 warmup, 3 passes) is the smoke test before the full
run. `--device gpu,cpu` adds the CPU leg. A run prints one `result:` JSON line
per (device, op) with `median_gbs`, `min_gbs`, `max_gbs`, `spread`,
`stability`, `check` and `pct_of_spec`, then `peak (gpu): <GB/s> = <x>% of
614 GB/s; <y>% of 273 GB/s`.
