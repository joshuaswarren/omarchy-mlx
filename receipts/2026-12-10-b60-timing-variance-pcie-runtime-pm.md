# B60 dense-SDPA timing variance — measured lever: PCIe runtime PM on the shared Thunderbolt chain

Lab host: 16-inch M1 Max MacBook Pro (G13C), Linux (aarch64, Arch kernel 7.3.0-2). The Intel Arc
Pro B60 (BMG G21, PCIe `0001:05:00.0`, `xe` driver, renderD130, driver
`anv`) swings 2.4–2.7x on identical GPU work — e.g. the dense-SDPA
fallback in `omarchy_sdpa_split_tests` bouncing 16.1 ms → 40.5 ms (one
window 173.9 ms), split-q8 bouncing 26.7 ms → 74–86 ms. This made every
B60 speed number suspect until a reproducing lever was found.

## Observed

The slow state tracks `power/control` on the B60's upstream
Thunderbolt path. With `auto` (the kernel default) it appears
probabilistically — 4 of 7 runs after 45 s idle gaps in the first
matrix, mid-burst inside two sustained-load captures, and again in a
next-day replication at 60 s gaps. Every `on` run — with or without
idle gaps — was fast (14 recorded). Whether the underlying mechanism
is a PCIe link power state was not directly observed;
`power/control` is the measured lever that separates the two
outcomes, and `on` produced no slow run.

Evidence record. Probe: an uncommitted lab `TEST_CASE` in
`overlay/tests/omarchy/test_sdpa_split.cpp` over source `93959e19`
(shape 8 q-heads / 8 kv-heads / q_len 2048 / k_len 2048 / hd 128 /
bf16; two in-process arms — `fallback` = dequant+dense via
`MLX_OMARCHY_SDPA_SPLIT_Q8=0` (5 dispatches) and `split` = chunked
split-q8 (26 dispatches); median of 30 iters after warmup).
Invocation per run, serialized under the lab GPU lock:

    flock /tmp/m1-gpu-b60.lock env \
      VK_DRIVER_FILES=/usr/share/vulkan/icd.d/intel_icd.json \
      MLX_OMARCHY_ALLOW_NON_APPLE=1 MLX_OMARCHY_FOREIGN_ICD=1 \
      .work/build/tests/omarchy/omarchy_sdpa_split_tests -tc='<probe>' -s

Driver build: anv `vulkan-intel` 26.3.1-3
(`DRIVER_ID_INTEL_OPEN_SOURCE_MESA`), kernel
`7.3.0-2-20261110.1-lab-ARCH`, device `Intel(R) Arc(tm) Pro B60
Graphics (BMG G21)` at Gen1 x1.

Slow classification (stated up front for this record): a run is slow
when its fallback median is >= 24 ms — 1.5x the ~16.0 ms fast-state
median. Observed medians are bimodal (15.7–17.2 ms vs 39.8–173.9 ms;
nothing between the modes), so the boundary does not move a run's
class.

Every run in the record is counted; no exclusions were taken beyond
the probe's in-run warmup. Per-run fallback medians (ms):

| PM setting | Idle gap | Runs | Slow | Per-run fallback medians |
|---|---|---|---|---|
| `auto` | none (back-to-back) | 10 | 0 | ~16.0 each (disk log survives for 6: 16.08, 16.03, 16.08, 16.01, 16.22, 16.22) |
| `auto` | ~2–5 s spacing (sustained capture A) | 25 | 6 | runs 1–18: 15.96–16.23; runs 19–24: 40.13, 41.63, 40.34, 41.08, 39.84, 40.59; run 25: 16.88 |
| `auto` | ~2–5 s spacing (sustained capture B) | 25 | 4 | runs 1–3: 39.97, 41.35, 40.94; runs 4–16: 15.97–17.22; run 17: 99.16; runs 18–25: 16.07–16.49 |
| `auto` | 45 s between runs | 7 | **4** | 3 fast (~16.0), 3 slow (~40), 1 deep-slow (173.9); per-run detail recorded in-session, not persisted to disk |
| `on` | none (back-to-back) | 8 | 0 | ~16.0 each |
| `on` | 45 s between runs | 6 | 0 | ~16.0 each |

The `auto` back-to-back cell's 0/10 was one clean block, not a rate:
the two sustained captures under `auto` (also near-back-to-back) hit
the slow state mid-burst, which is what the `power/control=on`
comparison rules on.

Replication next day, same toggles, new probe build (fast-state
fallback 6.4 ms / flash 78.6 ms — the dense arm reaches a different
kernel in this build): `auto` + 45 s gaps produced 0 slow medians in 6
recorded runs plus 1 run SIGTERM-killed before printing (no-data, not
counted fast); `auto` + 60 s gaps produced slow or partially-slow
windows in 2 of 6 runs (run 1: fallback 6.7 fast with flash arm 156.3;
run 2: fallback 22.5, flash 112.0) plus 1 SIGTERM kill. The slow state
is probabilistic per idle window — `auto` produced it in two separate
sessions, `on` produced none in 14+ runs; the 45 s arming gap is an
approximate threshold, not a constant.

Within a slow window the state flips cleanly at ~1-2 s boundaries —
one run can show the fallback phase slow while its split phase is fast
in the same process (and in the replication, the flash arm slow while
fallback was fast) — consistent with a state outside the GPU
execution path, not a kernel or pipeline property.

## Ruled out (all verified during captured slow windows)

- GT core frequency: `tile0/gt0/freq0/act_freq` pinned at 2400 MHz
  through a live slow window
- Thermals: 30-41 °C under load (`hwmon14`, crit ~100 °C)
- Power cap: ~90 W draw vs 200 W `power1_cap`
- Link speed renegotiation: `current_link_speed` = `max_link_speed` =
  2.5 GT/s, `current_link_width` = `max_link_width` = 1
- Other render-node clients: `fuser /dev/dri/renderD130` empty
- CPU contention: 8-way `yes`-hog stress does not reproduce
- Concurrent Apple-iGPU load: no effect
- Display scanout on the B60: all card3 connectors disconnected
- GT idle residency: ~94% busy during the slow state (the GPU is
  executing, just slower per dispatch — uniform per-dispatch cost)

## Topology

Both eGPUs share one Thunderbolt/USB4 switch (`0001:03:00.0` uplink):
the B60 hangs off `0001:04:01.0`, the RTX 5060 Ti off `0001:07:00.0`.
The B60's downstream link negotiates Gen1 x1. `power/control` was
`auto` on every device in the path (kernel default); the NVIDIA
endpoint is `on`.

## Timing-protocol requirements for any B60 speed claim

1. `sudo sh -c 'echo on > /sys/bus/pci/devices/<dev>/power/control'` for
   every device on the B60's TB chain (`0001:01:00.0`, `0001:02:00.0`,
   `0001:03:00.0`, `0001:04:01.0`, `0001:05:00.0` on this host), or keep
   the GPU under continuous load between measurement windows.
2. Keep every run in the record; define any exclusion rule before
   running (e.g. shape-exact JIT warmup) and state which runs it
   dropped — a slow window can cover an entire 30-iteration median.
3. Re-verify medians across 3+ separated runs; a single "stable" run is
   not evidence the device stayed fast.
4. Restore `auto` afterward unless Main says otherwise — `on` is a
   lab-benchmark precondition, not a product default.

First-run slowness (up to ~941 ms) has a second, independent component:
anv shader JIT/fossil-cache warming per new shape. It fades within a
process and across runs; discard it with shape-exact warmup.

## Follow-ups owned by future lanes

- Decide whether the lab host gets a persistent udev rule pinning
  `power/control = on` for the eGPU TB chain during benchmark windows
  (Main's call; not a product change).
- Re-validate all prior B60 speed claims taken with runtime PM `auto`
  after 45 s idle — including the #2053 A/B table (direction holds;
  magnitudes may differ under a stable link).
- If a product-side mitigation is wanted: a tiny keep-warm dispatch in
  the omarchy backend's submit path, or an xe-driver fix so TB-tunneled
  endpoints don't enter the slow state under bursty load.
