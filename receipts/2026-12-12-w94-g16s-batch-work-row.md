# Receipt: G16S (M4 Pro) Round 2 — moe_q4_decode_budget=30000; prefill stays inherited; nvfp4 60000 re-verified

Date: 2026-12-12. Hardware: Apple M4 Pro (`Apple M4 Pro (G16S B1)`),
Linux aarch64, kernel 7.3.0-11-1-ARCH, Borealis driver
(Mesa 26.3.0-devel git-78d870ebcc, Honeykrisp lineage). Host is a lab
placeholder; all bench legs ran one-at-a-time under `/tmp/m1-gpu.lock`.

## Claims

1. `moe_q4_decode_budget=30000` on `Qwen1.5-MoE-A2.7B-Chat-4bit`
   (affine Q4, GatherQmmQ4* family): env-proxied ABBA dose sweep gives
   decode **+2.5% / +3.0%** across two independent interleaved rounds
   against the inherited 60000 (combined n=12/arm, min-dose 121.0 >
   max-base 118.5 tok/s). Doses 20000 +1.7%, 40000 +1.7%, 80000 -4.2%.
   Greedy ids_sha `fa43b05d16` identical on every leg.
2. `prefill_budget` stays 0 (inherits 15000): Qwen3-4B-4bit prefill
   doses 8000/25000/40000/80000 measure +0.0%/+0.8%/-0.7%/-3.8% —
   no dose clears the +3% bar and 80000 regresses. A ~2900-token
   confirmation round on the best dose (25000) measures +0.6%.
3. `moe_decode_budget=60000` re-verified on the nvfp4 surface:
   `Inkling-2-Mini-4bit` (~17.3 GB weights) **loads inside this box's
   18.44 GiB heap budget** — decode 40000 -0.8%, 80000 -6.4% vs the
   60000 row; ids_sha `191fa2207d` identical on every leg.
4. ANE node `/dev/accel/accel0` answers `GET_CAPS`: abi=3,
   chip_family=16 — T6040 enumerates through the in-tree `ane_t6021`
   driver bound to `apple,t6041-ane`, matching the README row. No H16
   program exists, so the bit-exact matvec gate cannot run on this
   chip; the remaining unprobed ABI-3 part is T6000 (G13S).

## Provenance

- Wheel: `mlx_omarchy-0.32.4.dev202612120109+f7c556d0e36fd5ab80515633997d1e6257d31e66`
  (w7x-g15s-kit asset), `mlx.core` reports
  `0.32.4.dev202612120109+f7c556d0e36f`.
- `mlx-lm 0.32.0` patched with the v0.7.56 vendored serve-patch series
  (`install.sh --patch-venv`, `MLX_OMARCHY_VERSION=v0.7.56`; series
  `patches/mlx-lm-0.32`). mlx-lm 0.32.2 fails one hunk
  (`mlx-lm-server-skip-logprob-read`), so the venv is pinned to 0.32.0.
- Harness: fresh process per leg, `stream_generate`, greedy
  `temp=0`, `MLX_OMARCHY_BATCH_WORK=<dose>` flat-override per leg,
  `flock /tmp/m1-gpu.lock` serializing the device. Inkling legs loaded
  with `load_model(strict=False)` — the snapshot carries 40
  `experts.*.global_scale` export tensors the runtime class does not
  consume (affine mode); every arm shares the loader so leg-to-leg
  comparisons are self-consistent.
- Heap: `vulkaninfo` reports a single 23.28 GiB heap, 18.44 GiB
  budget — Inkling fits; on the 7.64 GiB-heap M3 Air it cannot
  (receipts/2026-12-12-w94-g15g-m3air-round2-calibration.md).
- Long jobs ran as `systemd-run` transient units: `lab exec` session
  reaping kills process groups on disconnect (~2 observed losses).

## moe_q4 dose sweep — Qwen1.5-MoE-A2.7B-Chat-4bit decode tok/s

Round 1 (3 ABBA pairs per dose, base=60000):

| dose | base med | dose med | delta |
|---|---|---|---|
| 20000 | 118.3 | 120.3 | +1.7% |
| 30000 | 118.3 | 121.3 | +2.5% |
| 40000 | 118.2 | 120.2 | +1.7% |
| 80000 | 118.4 | 113.4 | -4.2% |

Round 2 confirmation (dose 30000, 3 ABBA pairs):

| | base 60000 | dose 30000 |
|---|---|---|
| n | 6 | 6 |
| med | 117.6 | 121.2 |
| min–max | 115.9–118.1 | 121.0–121.3 |

Combined: dose 30000 med 121.2 vs base 117.6 → **+3.0%**, zero range
overlap, ids_sha `fa43b05d16` everywhere. Prefill ~525–541 tok/s flat
across all arms (the env override raises every field; the prefill
channel was already measured flat on this box).

## prefill dose sweep — Qwen3-4B-4bit prefill tok/s (3 ABBA pairs/dose, base=15000)

| dose | base med | dose med | delta |
|---|---|---|---|
| 8000 | 746.6 | 746.9 | +0.0% |
| 25000 | 747.5 | 753.8 | +0.8% |
| 40000 | 747.8 | 742.6 | -0.7% |
| 80000 | 747.2 | 718.8 | -3.8% |

2331-token confirmation, dose 25000: 745.0 base vs 749.3 → +0.6%.
ids_sha `3c0a3c8bd2` identical on every leg.

## nvfp4 moe_decode screen — Inkling-2-Mini-4bit decode tok/s (2 ABBA pairs/dose, base=60000)

| dose | base med | dose med | delta |
|---|---|---|---|
| 40000 | 54.0 | 53.5 | -0.8% |
| 80000 | 53.9 | 50.5 | -6.4% |

Inkling decode ~54 tok/s (~18.5 ms/token) at the 60000 row; ids_sha
`191fa2207d` identical. The existing row stands.

## ANE probe

```
$ ane_caps_probe.py on /dev/accel/accel0 (apple,t6041-ane node)
VERSION: major=3 minor=1 patchlevel=0
GET_CAPS: abi=3 chip_family=16 section_size=16 bind_size=0 exec_io_size=16
```

T6040 is covered by the ABI-3 table via the `apple,t6041-ane`
compatible and needs no new row. `omarchy-ane` still ships no H16
program, so `omarchy-ane-smoke` remains `unavailable` here and the
H13-matvec bit-exact gate cannot run on this chip.
