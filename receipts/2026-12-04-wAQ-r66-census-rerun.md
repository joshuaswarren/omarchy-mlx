# R66: DEC-13 census rerun on m6 (G18G) vs the 2.87/4.27 baseline

Row R66 (Parity-M6). Guard-queue rerun executed 2026-12-03 12:59Z on m6
(boot 3f1b3c10, kernel 7.1.12-aurora-m6usb-ARCH) by the staged
`run-ticket2.sh` through `m6-gpu.queue` (idle-guard job
`census-r66-rerun`, lane lab-wAQ, FOREIGN-GPU count 0, GPU-TIMEOUTS
delta 0). Raw capture: `m6:~/scratch/wAQ-dec13/r66-rerun-receipt.md`
(+ `out-r66/`, `rerun/`). Driver: mesa-g18 1:26.1.4.git6db3ae9140-27
(built Oct 24) — unchanged from the Dec-2 blocked verification.

## Baseline vs rerun

| probe | DEC-13 baseline (Nov boot) | rerun (Dec 3) | verdict |
|---|---|---|---|
| 2B decode (SiddhJagani/Qwen3.8-2B-mlx-4Bit `0867d98b`, ctx512) | 2.87 tok/s (ref 12.39) | 8.81 tok/s (ref 29.94) | 3.1x, boot churn |
| 4B decode (mlx-community/Qwen3-4B-Instruct-2507-4bit `50d42775`, ctx512) | 4.27 tok/s (ref 72.16) | 7.15 tok/s (ref 74.39) | 1.7x, boot churn |
| peak DRAM bandwidth | 18.8-18.9 GB/s (uncached) | 19.1 GB/s (26.84 GB / 1.40 s) | **unchanged — the cached path has not landed upstream** |
| CDM turnaround (mask 0xfffff vs none, 200 iters) | — | 11.4 us/dispatch gpu both masks; wall 28.2 vs 22.9 us | barrier masks make no gpu-time difference |
| GPU timeouts | — | before=0 after=0 delta=0 | clean |

## Reading

- The qualified memory path still has not reached m6: peakbw 19.1
  GB/s is the uncached baseline within noise. The cached-path fix is
  not on joshuaswarren/mesa-1 main (checked 2026-12-04: latest is
  ec77ba0fc96, no cached/SMMU weights-window commit) and mesa-g18 on
  the host predates the Nov-29 root cause.
- The 2.87->8.81 and 4.27->7.15 moves are therefore boot/kernel churn
  (new boot pin), not the memory path: every decode still runs at
  roughly a quarter of its macOS par through the same uncached
  ceiling. The DEC-13 root cause (uncached DRAM ceiling, not P-state,
  not CDM barriers — the turnaround matrix is mask-insensitive at
  11.4 us gpu) stands.
- The staged ticket stays armed: it re-fires on qualifying driver
  landings, and this receipt is the comparison anchor (2.87/4.27 vs
  8.81/7.15 @ 19.1 GB/s) for the post-fix run.

## Artifacts

- m6 `~/scratch/wAQ-dec13/`: `r66-rerun-receipt.md` (raw), `out/`
  (baseline census), `out-r66/`, `rerun/`, `run-ticket2.sh`,
  `dec13-m6-root-cause.md`.
- Baseline table source: `dec13-m6-root-cause.md` rows
  (`697272134f42` 2B / `efb521ae04af` 4B libmlx stamps).
