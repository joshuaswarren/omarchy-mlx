# B60 dense-SDPA timing variance — root cause: PCIe runtime PM on the shared Thunderbolt chain

Lab host `jw16mbp1-linux` (aarch64, Arch kernel 7.3.0-2). The Intel Arc
Pro B60 (BMG G21, PCIe `0001:05:00.0`, `xe` driver, renderD130, driver
`anv`) swings 2.4–2.7x on identical GPU work — e.g. the dense-SDPA
fallback in `omarchy_sdpa_split_tests` bouncing 16.1 ms → 40.5 ms (one
window 173.9 ms), split-q8 bouncing 26.7 ms → 74–86 ms. This made every
B60 speed number suspect until the mechanism was isolated.

## Verdict

The slow state is a PCIe link power state on the Thunderbolt chain, not
a GPU property. Runtime PM (`power/control = auto`, the kernel default)
on the B60's upstream TB path plus an idle gap lets the link drop into a
low-power state; the next workload then runs its entire dispatch stream
at ~2.4-2.7x until sustained traffic re-arms full-rate operation.
Forcing `power/control = on` on the chain eliminates the slow state
completely, including across idle gaps.

Evidence matrix (`omarchy_sdpa_split_tests` timing probe, median of
10 iters after warmup, serialized under the lab GPU lock):

| PM setting | Idle gap | Slow runs |
|---|---|---|
| `auto` | none (back-to-back) | 0/10 |
| `auto` | 45 s between runs | **4/7** |
| `on` | none | 0/8 |
| `on` | 45 s between runs | **0/6** |

Within a slow window the state flips cleanly at ~1-2 s boundaries —
one run can show the fallback phase slow while its split phase is fast
in the same process — consistent with a link-level state, not a kernel
or pipeline property.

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

## Topology (why this bites here)

Both eGPUs share one Thunderbolt/USB4 switch (`0001:03:00.0` uplink):
the B60 hangs off `0001:04:01.0`, the RTX 5060 Ti off `0001:07:00.0`.
The B60's downstream link negotiates Gen1 x1 — every command submission
and fence waits on a shared, PM-managed link. `power/control` was `auto`
on every device in the path (kernel default); the NVIDIA endpoint is
`on`.

## Timing-protocol requirements for any B60 speed claim

1. `sudo sh -c 'echo on > /sys/bus/pci/devices/<dev>/power/control'` for
   every device on the B60's TB chain (`0001:01:00.0`, `0001:02:00.0`,
   `0001:03:00.0`, `0001:04:01.0`, `0001:05:00.0` on this host), or keep
   the GPU under continuous load so the link never sleeps.
2. Discard warmup iterations AND whole-run outliers — the slow state
   can cover an entire 30-iteration median window.
3. Re-verify medians across 3+ separated runs; a single "stable" run is
   not evidence the link stayed awake.
4. Restore `auto` afterward unless Main says otherwise — `on` is a
   lab-benchmark precondition, not a product default.

First-run slowness (up to ~941 ms) has a second, independent component:
anv shader JIT/fossil-cache warming per new shape. It fades within a
process and across runs; discard it with shape-exact warmup.

## Follow-ups owned by future lanes

- Decide whether jw16 gets a persistent udev rule pinning
  `power/control = on` for the eGPU TB chain during benchmark windows
  (Main's call; not a product change).
- Re-validate all prior B60 speed claims taken under link sleep —
  including the #2053 A/B table (direction holds; magnitudes may differ
  slightly under a stable link).
- If a product-side mitigation is wanted: a tiny keep-warm dispatch in
  the omarchy backend's submit path, or an xe-driver fix so TB-tunneled
  endpoints don't enter the slow link state under bursty load.
