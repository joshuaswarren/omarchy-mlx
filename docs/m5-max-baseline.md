# M5 Max daily-driver baseline

Status of the 14-inch M5 Max (T6050, `G17C B1`) as a Linux daily driver. The
machine has 128 GB of unified memory and a 40-core GPU. This page records the
memory bandwidth target, the MLX and ANE throughput targets, and the device
status. Each row comes from a receipt in this repository or from a named
reading.

## Memory bandwidth

Apple rates the 128 GB M5 Max part at **614 GB/s**
([specification](https://support.apple.com/en-us/126318)). On Linux the GPU
reached **563.65 GB/s (91.8% of spec)** in a 512 MiB streaming read, taking
the median of the peak read rates from five runs under concurrent CPU load.

| State | DRAM bandwidth | Source |
| --- | --- | --- |
| Apple specification, 128 GB, 40-core GPU | 614 GB/s | Apple specification page |
| Vulkan streaming read, `vkbw` | 563.65 GB/s (91.8%) | [Five runs and checksums](../receipts/2026-12-27-m5-max-memory-bandwidth/) |
| llama.cpp Q4_K_M dense decode, before the PMP AGX bandwidth vote | 102.0-108 GB/s | the private lab journal of 2026-12-10 |
| MLX decode kernels, after the PMP vote on the board tree | `GatherQmmNvfp4` at 400.7 GB/s; `QmmVecQ4` at 344-550 GB/s | [receipts/2026-12-19-g17c-qwen4-moe-router-epi-fusion.md](../receipts/2026-12-19-g17c-qwen4-moe-router-epi-fusion.md) |

The PMP bandwidth vote is the boundary. `aurora-silicon/linux` main carries the
T6050 PMP wiring for the K114c and K116c boards. A tree without it caps a
1-token decode stream near 105 GB/s. A Mesa compute-resource A/B on that tree
measured flat, 40.89 against 41.19 tok/s, so the ceiling was the kernel's DRAM
request, not a userspace report (the private lab journal of 2026-12-10).

The distance from there to 614 GB/s is per kernel, not per chip. The decode
kernels in the table sit at 56 to 90 percent of the specification on their own
weight streams. The next work is kernel-side: more bytes in flight per
workgroup, and fewer dependent dispatches per token.

## MLX throughput targets

| Cell | Target | Current reading | Ratio | Source |
| --- | --- | --- | --- | --- |
| Qwen3.8-2B 4-bit decode, ctx 512 | 220.36 tok/s, same box on macOS Metal | 41.665 tok/s | 0.189 | [decode leaderboard](decode-leaderboard.md) |
| Qwen3.8-2B 4-bit steady decode, 1/median-token method | 283.3 tok/s, same box on macOS Metal | 31.6 tok/s | 0.112 | the private lab receipt `2026-11-23-m5-macos-mlx` |
| Qwen3-4B 4-bit decode | macOS pair not measured | 16.04 tok/s | not ranked | [decode leaderboard](decode-leaderboard.md) |
| Inkling-2-Mini 4-bit plain decode | 90 tok/s | 84.81 and 85.05 tok/s; pipelined step 11.81 ms | 0.94 | [receipts/2026-12-18-g17c-inkling-decode-levers-falsified.md](../receipts/2026-12-18-g17c-inkling-decode-levers-falsified.md) |
| Inkling-2-Mini 4-bit prefill, 838-token prompt | macOS pair not measured | 90.7 tok/s | not ranked | [receipts/2026-12-02-w8a8-prefill-shadow-quant-m5-nax.md](../receipts/2026-12-02-w8a8-prefill-shadow-quant-m5-nax.md) |
| Inkling-2-Mini 4-bit prefill, 2048-token prompt | macOS pair not measured | 419.92 tok/s at step 128; 598.05 tok/s at step 256 | not ranked | [receipts/2026-12-18-g17c-qmv-b4-lanes-exact.md](../receipts/2026-12-18-g17c-qmv-b4-lanes-exact.md) |

The 2B decode cell is the largest gap and the headline target. Its macOS arm is
a measured same-box pair: same weights snapshot `0867d98b`, 512-token prompt, 64
greedy tokens, one token digest on both sides. The gap is 5.3x on the wall method
and 9x on the steady method. Both rows are in the leaderboard.

Three facts bound the gap.

- **Prefill is not the bottleneck.** The 2B prefill cell reads 372 tok/s at
  ctx 2048 on Linux (the private lab receipt
  `2026-11-29-m5-g17c-decode-gap-levers`). The decode loop is the gap.
- **The 90 tok/s Inkling target is a 6 percent step difference.** 90 tok/s is
  11.11 ms per step against the current 11.81 ms. Every lever measured against
  it in the falsified-levers receipt above was slower, not exact, or both.
- **The dispatch floor binds.** 3.78 us per dependent 1-element dispatch, 953
  dispatches per token, is 3.6 ms of an 11.81 ms step. The floor does not predict
  a saving from cutting dispatches: the fused MessageGate arm removed 96 of them
  and came out 0.3 ms per token slower.

Compare only against the same model, quantization, prompt and thermal
procedure. Do not use a base M1 or an M1 Max as the denominator: the bandwidth
class differs by 1.5x to 6x.

## ANE targets

No measured ANE row exists for the M5. In the published chip coverage table
(community rows, 2026-10-01) the `t603x` and `T8132+` row that covers M4 through
M6 has zero Linux deep rows, zero macOS deep rows and zero quick rows
([ane-turn-on-data.md](ane-turn-on-data.md)). A whole-chip ANE target is not
stated here until at least one Linux deep row and one macOS deep row exist.

Two measured facts set the shape of the work.

- **The M5 ANE carries an exclave.** The v2 probe patterns cover it; the older
  pattern set does not ([ane-turn-on-data.md](ane-turn-on-data.md)).
- **The crossover contract decides when an ANE region beats the GPU.** On M4
  the macOS host floor is about 90 us per evaluation, and the crossover sits
  near 23 us of ANE work ([ane-hwx-format-notes.md](ane-hwx-format-notes.md)).
  The Linux path bypasses CoreML and uses the `omarchy-ane` driver, so the M5
  floor is an open measurement, not a transferred number.

The nearest real measurement is 8 Qwen3-4B decoder layers at 1 token, 84.3 ms
total, 10.5 ms per layer, 8 programs per layer at 1.1-1.6 ms each, relative L2
error `1.479e-03` and cosine `0.999998927` (the private lab receipt
`2026-11-23-g529-m5-ane-layers-0-7`). Thirty-six layers at that per-layer cost is
about 379 ms per token, 2.6 tok/s, before any copy or IPC cost is added.
GPU decode stays the default until a full-model ANE step beats it.

## Device status

The default boot runs the `aurora` kernel line at
`7.3.0-k114c-ARCH-m5-3in1r2`, with a device tree that carries display routes for
all three USB-C ports.

| Device | State | Evidence |
| --- | --- | --- |
| Studio Display 5K | Works on the left-back USB-C port at 5120x2880, 60 Hz, with camera, microphone, speakers and DCP DP-tunnel routing. Became the default tree on 2026-12-14. | the private lab receipt `w7C/m5-3port-asd-20261214` |
| Second and third displays | Routes register on all three ports and the PHYs carry the loader's tables. A Studio Display on the right and the left-front port is not recorded. | same receipt |
| Wi-Fi | Up on the daily2 tree. A device-tree graft that added the upstream PCIe and DART nodes took it down on 2026-12-02; the merge backup was restored and the machine answered ssh again over the wired address. | the private lab handoff of 2026-12-02 |
| Wired Ethernet, onboard 10G | Works. The onboard NIC comes up at a 10000 Mb/s link and carries ssh. | the private lab journal of 2026-12-02, candidate A4 |
| Wired Ethernet, USB adapter | Works on the left-front USB-C port (RTL8156). | the private lab journal of 2026-11-12 |

The 2026-12-02 reading is the connectivity baseline. On that day three device
tree candidates were armed and booted one at a time. Candidate A4 came up with
the 10G Ethernet port, the 5K Studio Display, the internal panel and Wi-Fi live
together, and the machine answered ssh over the wired address. That combination
is the definition of a working daily driver, and every later tree is judged
against it.

Two rules follow from the same day. A plain reboot must land on a tree that
keeps that combination. A device-tree change is staged under a new file name
with the old tree kept as a backup, never written over the default.

## Default-boot check

The `M5 Max default-boot check` workflow
([.github/workflows/m5-boot.yml](../.github/workflows/m5-boot.yml)) answers
the first rule in CI. Dispatch it from `main` with
`reboot_method = systemctl-reboot`: one job labels the current boot and
reboots the machine; the next job is queued and the runner service picks it
up when the machine returns on its own, then runs
`scripts/ci/m5_boot_check.py probe` and `gate`.

The gate passes when the boot label changed, the probe ran within 1800
seconds of boot, and all four detections hold:

| Detection | Passes when |
| --- | --- |
| Wi-Fi | an 802.11 PHY exists and one of its interfaces is up and associated (`operstate` `up`) |
| Wired Ethernet | a physical Ethernet interface has carrier, is up, and negotiated 1000 Mb/s or faster |
| Studio Display 5K | a DRM connector is `connected` and offers `5120x2880` |
| MLX/NAX default-on | a bf16 matmul under `MLX_OMARCHY_TRACE_DISPATCH=1` dispatched a `Nax` kernel on a device named `M5 Max`, with no NAX env knob set and the provenance line read |

The receipt carries the boot label (a digest of `boot_id`), the kernel,
uptime, the interface, connector and kernel facts, and the provenance line.
Host identity (addresses, MACs, hostnames, serials) fails the gate with exit
6; the collectors' `Redactor` is the rule. `reboot_method = external` verifies
a machine that was power-cycled before the dispatch and labels the reboot as
not commanded by CI. `reboot_method = none` measures without rebooting and
fails with exit 5 by design.

The runner needs the `m5-max` label, a runner service enabled so it returns
after reboot, the omarchy-mlx venv at
`/usr/lib/omarchy-mlx/venv/bin/python`, and passwordless sudo for
`systemd-run` and `systemctl reboot`.

## Requirements

- A 128 GB M5 Max. Apple sells that part with the 40-core GPU and 614 GB/s
  only; the 460 GB/s part is 32-core and has no row in this repository.
- The `aurora` kernel line, kernel `7.3.0-k114c-ARCH-m5-3in1r2` or newer, built
  with the T6050 PMP wiring.
- The Borealis Mesa driver reached through `aurora_icd.aarch64.json`. Release
  v0.7.39 added the Aurora driver id the M5 reports; 0.7.28 and older accept
  only the stock Honeykrisp id and cannot use an M5 GPU.
