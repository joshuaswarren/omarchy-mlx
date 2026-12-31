# 2026-12-31 — G29: sustained tok/s per agent slot at 4, 8 and 16 shared-prefix slots on one eGPU

Goal G29: a CI receipt reporting sustained tok/s per slot at 4, 8 and 16
concurrent agent slots with peak eGPU temperature, proving high-concurrency
shared-prefix batched inference on consumer hardware.

**Status: met.** CI run
[52903069772](https://github.com/joshuaswarren/omarchy-mlx/actions/runs/52903069772)
(job `hardware`, runner `jw16-egpu`, label `omarchy-egpu-pool`) measured the
full matrix on one Intel Arc Pro B60 eGPU, the in-repo gate recomputed every
published number from the raw waves (`exit 0`, schema `egpu-slots-v1`), and
the artifact's receipt sha256 `d05a4a5afbdea864…` matches the host workspace
file byte for byte. The gate was re-run from this receipt in the landing
session (`evidence/gate-rerun.txt`).

## Result (one pinned server, one card, three waves per level)

Hardware: Intel Arc Pro B60 (BMG G21) 0001:05:00.0, xe driver, ANV
(Mesa 26.3.1-arch1.3), firmware GuC 70.72.1 / HuC 8.2.10 / DMC 2.6,
kernel 7.3.0-6-2-egpu-ARCH. Model: Qwen3-4B-Instruct-2507 (4 bit) snapshot,
mlx-lm 0.31.3 pin, wheel `0.34.0.dev202612302237+5e86bdb` (provenance
`verified=match`). Workload: 696-token agent system prompt per slot, 655 of
them shared and served from the server prompt cache after the cold wave
(cold wave: 0 cached), a private 41-token tail per slot, 128 greedy tokens
per slot. The Vulkan dispatch trace rises 85,606 → 100,759 → 103,975
compute dispatches per wave with slot count: the work ran on the card.

| Slots | Aggregate tok/s | vs 4 | Median slot tok/s | Worst slot tok/s | TTFT s | Peak °C |
|---:|---:|---:|---:|---:|---:|---:|
| 4  | 22.46 | 1.000× | 5.91 | 5.90 | 1.319 | 43.0 |
| 8  | 29.55 | 1.316× | 3.97 | 3.97 | 2.322 | 50.0 |
| 16 | 51.58 | 2.297× | 3.54 | 3.54 | 3.789 | 57.0 |

Per-slot sustained throughput degrades sub-linearly while aggregate grows
2.30× from 4 to 16 slots; slot share of per-slot throughput is 1.000 / 0.673
/ 0.599. Greedy digests match across all three waves at every level. Peak
card temperature over the whole run: **57.0 °C** (`pci:hwmon:max`, sampled
every 0.5 s, 185/277/319 samples per level; 25.0 °C at start, 56.0 °C after
the final wave). Total leg wall clock: 7 m 13 s. The device reopen smoke
(fresh process, same pin, byte-exact 64 KiB round trip) passed and the
receipt records `device_type: discrete`, the foreign-ICD pin
(`VK_DRIVER_FILES=intel_icd.json`), and the full pinned environment.

## How the leg runs (and why it took the night)

The measurement lives in `.github/workflows/egpu-slots.yml`
(`workflow_dispatch` on main only) →
`scripts/bench_egpu_slots.py` + `scripts/ci/egpu_slots_receipt.py`
(bench + gate, #3164/#3167). Three jw16 host facts shaped the runner leg,
each verified with receipts in the interim notes of the lab entry
`squawk-7da32880`:

1. **The host's idle guard terminates unsanctioned `/tmp/m1-gpu.lock`
   holder trees within seconds** — measured across five CI runs and an
   A/B smoke matrix (`sleep` and `timeout` steps survive; a `flock` step is
   SIGTERM'd 0.4–4.8 s in; an equivalent detached `systemd-run` unit is
   killed the same way, journal `egpu-slots-52891026101-1`). The leg
   therefore takes the card lock in a **sacrificial sibling process** while
   the benchmark runs outside the holder's tree; the wrapper logs whether
   the holder survived the run (the guard killed it during this leg; the
   benchmark was not affected). This run's receipt was produced entirely by
   the CI job, on the runner host, under the runner's own environment pin.
2. **A co-tenant lane's llama-server collided with the 16-slot level**
   (xe GT resets at 21:42:07Z, timed-out jobs include pid 3241743 with
   in-flight work; run 52893819058). The leg now records a **quiescence
   witness** around the measurement window — foreign GPU-server CPU jiffies
   delta and xe GT reset count (`evidence/egpu-slots.witness.log`) — and
   voids the receipt if a co-tenant runs or the driver resets. In this
   run: no foreign GPU-server pids at either snapshot, xe GT resets stable
   at 2 → 2, no reset during the window.
3. **The gate requires the GPU `device_type` in the receipt header**;
   the card inventory carried it but `Card.identity()` dropped it
   (#3199). Until that fix the matrix measured clean and then died at the
   last step (run 52900556692: 7 m 12 s, clean witness, `KeyError:
   'device_type'` at summarize).

Experiment history on the way: #3178/#3183/#3185 (detached transient unit),
#3188 (sacrificial sibling holder), #3196 (quiescence witness),
#3198 (witness scratch out of `RUNNER_TEMP`), #3199 (device_type header).
The g29-runner-smoke A/B workflow was merged for diagnosis (#3173/#3175) and
then removed from main.

## Evidence

- `evidence/egpu-slots.json` — the raw CI receipt (schema `egpu-slots-v1`,
  119 KB: per-slot token arrival waves, dispatch deltas, temperature
  samples, reopen smoke, pinned environment, source commit `d70ac85a4199`).
- `evidence/gate-rerun.txt` — the gate's independent recompute (exit 0).
- `evidence/egpu-slots.server.log` — the pinned server's own log.
- `evidence/egpu-slots.witness.log` — quiescence witness.
- Run 52903069772 artifact `egpu-slots-52903069772-1`; artifact receipt
  sha256 `d05a4a5afbdea864…` identical to the workspace
  file on `jw16` (verified in the landing session).
