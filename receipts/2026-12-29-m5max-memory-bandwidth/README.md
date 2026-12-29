# M5 Max memory bandwidth — MLX streaming GB/s and % of spec

Date: 2026-12-29 (UTC). Host: m5max placeholder (Apple MacBook Pro 14-inch
PROLED XDR, M5 Max, 2026; T6050 / Mac17,11; 128 GB unified memory).

## Spec

Apple lists two M5 Max parts with different memory bandwidth: the 32-core GPU
part is 460 GB/s (sold with 36 GB) and the 40-core GPU part is 614 GB/s (sold
with 48, 64 or 128 GB) ([specs](https://www.apple.com/macbook-pro/specs/),
read 2026-12-28). This machine (128 GB) is the 40-core part, so its spec is
614 GB/s. The goal text named 273 GB/s; that figure is the DGX Spark (GB10)
and is not this chip's.

The script resolves the denominator instead of assuming it, and the receipt
records the rule that chose it and the source:

1. `--spec-gbs` (an explicit number wins; a comma list prints a percentage
   against each number).
2. `--gpu-cores` (table lookup: 32 -> 460, 40 -> 614).
3. The runtime core count: `vulkaninfo`'s `activeComputeUnitCount`
   (`VK_AMD_shader_core_properties2`, the field the omarchy backend itself
   reads in `overlay/mlx/backend/omarchy/device.cpp`), then the device tree's
   `apple,core-count`.
4. The memory configuration the spec page ties to each part, labelled
   inference (36 GB -> 460; 48, 64, 128 GB -> 614; a 128 GB machine reports
   about 122 GiB of `MemTotal`, matched within 10 percent).

A part that resolves to nothing prints `theoretical spec: UNKNOWN` with the
reason and reports no percentage; the GB/s are still measured.

Device-tree reading on this machine (read-only, 2026-12-29 05:45Z): the GPU
node is `/proc/device-tree/soc/gpu@2300000000`, compatible `apple,agx-g17s`,
with no `apple,core-count` property, so rule 3's device-tree half cannot fire
here. Whether `vulkaninfo` reports `activeComputeUnitCount` on this driver is
read at run time; if it does not, the receipt's `theoretical.selection` reads
`table: memory configuration (inference)`.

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
`verified=match`.

The structured receipt is one `result:` JSON line per (device, op) with
`median_gbs`, `min_gbs`, `max_gbs`, `spread`, `stability`, `check`,
`theoretical_gbps`, `pct_of_theoretical` and `pct_of_spec`, then a
`measured bandwidth:` headline (the best checked row and its percentage of
the resolved spec). `--json` writes the full record: the legs with every pass
time, `theoretical` (number, chip, variant, rule, source, reason),
`exact_command`, the `provenance` dict and line, the timing procedure, the
quiescence verdict, the loader-visible Vulkan devices (`vulkaninfo
--summary`), the ICD list, `/proc/device-tree/model`, physical memory, the
`MLX_*`/`VK_*` environment (secret-shaped names dropped), the load average
and the hottest hwmon sensor before and after. Before the record is written,
host and user names, home paths and dotted-quad addresses are replaced with
placeholders by the `Redactor` in `scripts/collect_common.py`; chip, model and
device names are kept. When that module is not importable the receipt is
still written but says `redaction.applied: false` and the run prints a
warning.

The quiescence verdict is a count of processes whose command line names a
model server plus the 1-minute load against the CPU count (a count and a
verdict, never raw process output). `busy` prints a warning and is recorded;
the run is not refused.

`--self-test` needs no mlx: it proves the byte accounting, the statistics,
the spec resolution, the percentage formatting, the memory refusal, the
redaction and the timed loop against a fake array module with a scripted
clock (51 checks). `tests/test_bench_memory_bandwidth.py` (45 tests, no mlx)
covers each contract.

## Environment (read-only, 2026-12-29 05:12Z to 05:18Z; re-read 05:45Z)

- kernel `7.3.0-k114c-ARCH-m5-3in1r2` #5 SMP PREEMPT_DYNAMIC, built
  2026-12-10 09:47:15 CST with gcc 16.1.1; boot id
  `44168e72-d483-48e9-8851-e92c63638556`; uptime 5 days 14 h at 05:14Z and
  5 days 14 h 57 min at 05:45Z (same boot).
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
  app and ffmpeg running; load average 5.37 falling to 1.23 over the first
  read, 1.89 / 2.60 / 2.21 at 05:45Z. `/tmp/m5-gpu.lock` does not exist (no
  lock held). The GPU is shared with the desktop.

## Result

Not measured in this receipt. The environment above is the read-only record
taken before the run; the M5 Max is lane w7C's machine and the run is
dispatched to that lane. Class: diagnostic (temp files under `/tmp`, deleted
after; the script removes a lock file it created).

Exact sequence for the owner lane, against this commit, from a container
where the M5 answers (every command starts bash as `env -u BASH_ENV -u ENV
bash --noprofile --norc`; `M5_WORD` is Joshua's message number):

1. `scp scripts/bench_memory_bandwidth.py scripts/mlx_provenance.py
   scripts/collect_common.py <m5>:/tmp/g04-membw/`
2. `M5_WORD=<n> tools/ssh-guard/ssh <m5> 'env -u BASH_ENV -u ENV bash
   --noprofile --norc -c "cd /tmp/g04-membw && python3 bench_memory_bandwidth.py
   --quick"'` (smoke test; prints the resolved spec and its rule)
3. same with `--lock /tmp/m5-gpu.lock --json /tmp/g04-membw/m5max-membw.json`
   (full run, in a quiet window: the desktop shares the GPU). Add
   `--spec-gbs 614,273` only to print the DGX Spark figure beside the chip's.
4. `tools/ssh-guard/ssh <m5> 'cat /tmp/g04-membw/m5max-membw.json'` (an
   allowlisted read)
5. `M5_WORD=<n> tools/ssh-guard/ssh <m5> 'env -u BASH_ENV -u ENV bash
   --noprofile --norc -c "rm -rf /tmp/g04-membw"'` (remove what was left
   behind)

Alternative without a copy: fetch this branch into an `~/src/omarchy-mlx-*`
worktree on the host and run `python3 scripts/bench_memory_bandwidth.py ...`
from there, which also puts the harness commit on the provenance line.

A run prints one `result:` JSON line per (device, op), then `measured
bandwidth: <GB/s> (<device> <op>) = <x>% of theoretical (614 GB/s, M5 Max
40-core GPU; <rule>)`. The receipt's Result section is filled from that
output.
