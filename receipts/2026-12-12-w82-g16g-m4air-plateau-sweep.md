# Receipt: G16G (MacBook Air 13-inch M4) lever sweep — calibrated row verified, env arms inside noise, one reject

Date: 2026-12-12. Hardware: Apple M4 (`Apple M4 (G16G B0)`, j713/t8132,
MacBook Air 13-inch 2025, 30 GB unified memory; the board's Vulkan
`memory_size`/`max_recommended_working_set_size` reports 16.5 GB),
Linux `7.3.0-4.m4next4-1-ARCH`, Borealis Mesa `a47a8a6766`,
`/dev/accel/accel0` present. Wheel `mlx-omarchy
0.32.4.dev202612112136+5caa93e7ca`. Host is a lab placeholder; every
bench leg ran one-at-a-time, fresh process per leg,
`MLX_OMARCHY_DEFER_TOKENS=0`, `--temp 0`, greedy.

## Claim

On this chassis the G16G `kBatchWorkCalibration` row
`{60000, 15000, 0, 40000}` is verified as calibrated and no
un-admitted `*_default*_part` lever clears the admission bar. The
board is at its memory-bandwidth wall on dense decode, so
kernel-variant levers cannot move the number.

## Row verification

Qwen1.5-MoE-A2.7B-Chat-4bit decode dose re-check (`MLX_OMARCHY_BATCH_WORK`
uniform env arm vs the built-in moe_q4=40000; 64-token decode,
prompt 427 tokens):

- BASE (row value 40000): 62.75 tok/s
- 20000: 63.17 (+0.7%), 60000: 62.35 (−0.6%), 80000: 62.08 (−1.1%),
  160000: 62.40 (−0.6%)
- `ids_sha256_16` `0d029fe9a9e5454a` identical on all legs; 160000
  also regresses prefill −7.9% (241.3 vs 261.9 ppts).

40000 stays the pick; the MacBook Pro calibration transfers to the
Air unchanged.

Mechanism note: `MLX_OMARCHY_BATCH_WORK` is a flat whole-table
override — `batch_work_budget()` (encoder.h) returns the env value
for every batch class before the per-cell dispatch, so each dose
leg caps the MoE decode batches (and all other batches) at the arm
value. The arms do exercise the `moe_q4_decode_budget` path; only
the relative-to-row claim rests on the proxy, which is the same
env-proxy convention the w7z G16G calibration used.

## Lever sweeps (Qwen3.8-2B-mlx-4Bit, p512 → prompt 418 tokens, 64-token decode)

Baseline decode ≈ 85–86 tok/s, prefill ≈ 530–537 tok/s across
sweeps. Greedy `ids_sha256_16` `a0879c83b7d117d4` identical on every
arm.

| arm | decode Δ | prefill Δ | verdict |
|-----|----------|-----------|---------|
| `NORM_APPLE_128=1` | −0.4% | −1.9% | flat |
| `GDN_DVSPLIT=1` | −0.5% | −0.6% | flat (G16C also regressive) |
| `MULTI_R2S32=1` | −0.5% | −0.2% | flat; ids clean despite fail-closed siblings |
| `SWIGLU_R1S4=1` | −0.4% | −1.6% | flat |
| `ROPE_NORM_SG128=1` | −0.9% | −1.4% | flat |
| `ROPE_NORM_PAIR_SG128=1` | −0.8% | −0.7% | flat |
| `SDPA_HD256_FAST=1` | +0.2% | −0.6% | flat |
| `BATCH_FIRST=128` | +0.7% | −0.1% | noise |
| `BATCH_FIRST=64` | −0.1% | −0.1% | flat |
| `BATCH_NODES=256` | −0.3% | −0.9% | flat |
| `DEFER_TOKENS=1` | +0.0% | −0.4% | flat |
| `MULTI_R2S16=1` | −0.1% | −0.1% | flat |
| `MULTI_4M_R2S15=1` | −0.6% | +0.3% | flat |
| `MULTI_3M_R2S31=1` | −0.6% | +0.2% | flat |
| `MULTI_3M_R4S8=1` | −0.7% | +0.2% | flat |
| `SWIGLU_R2S32=1` | −0.5% | +0.7% | flat |
| `SWIGLU_R2S16=1` | −0.1% | **−49.9%** | reject: prefill route regression (266.3 ppts) |

## SDPA HD256 pv-limit (un-gated default = Max-class 68 on a 10-core part)

Sibling rule is ~2 workgroups per GPU core (10-core part → ~20).
Qwen3.8-2B has 2 kv heads, so workgroups = 2 × ceil(keys/128):

- ctx ~1700, wg=28: BASE(68, variant on) 84.26 vs PV20(off) 83.65,
  PV16(off) 83.04, PV36(on) 83.27 — all ±1%, ids identical.
- ctx ~3700, wg=60: BASE(on) 82.07 vs PV80(on) 80.69/81.08,
  PV40(off) 80.78 — all ±1.5%, ids identical.

Variant on ≈ variant off at both workgroup counts on this part; the
inherited 68 default is neither helping nor hurting. Not admitted,
not rejected — the real edge needs wg>68 (ctx>4.3K), left unmeasured
as a calibration note for a future lane.

## NAX cooperative-matrix prefill (GDN_PREFILL_NAX_BF16=1)

+10% on RADV / +31.7–38% on RTX 5060 Ti on the sibling 9B model;
G16G admits `VK_KHR_cooperative_matrix`. At ctx 1642 on the 2B:
prefill 573.85 / 573.32 vs BASE 575.13 tok/s — flat, ids identical.
Either the route did not engage (C=16/Dk=Dv=128 shape gate) or the
kernel is a wash on this GPU.

## Bandwidth floor

mx.ones 2 GiB bf16 `.sum()` reduce, warm: 89.8 GB/s (kernel-limited
lower bound on device read bandwidth). Dense decode at ~85 tok/s on
~1.2–1.4 GB of 4-bit weights reads ~100–120 GB/s — at or above the
reduce kernel's own rate. All decode arms moving the same weight
bytes land within noise because the wall is bandwidth, not the
kernel.

## Not measurable on this board

- `moe_decode_budget` (nvfp4 GatherQmm, Inkling-2-Mini-4bit):
  17.3 GB weights vs the 16.5 GB GPU working set — same wall as the
  16 GB MacBook Pro; the 30 GB system memory does not lift it.
- MTP/`--mtp`: `mlx_lm.models.inkling2.mtp` requires
  `mtp.safetensors`; the 4-bit Qwen models do not ship one.
- ANE (`H16`): no auto-partitioned decode/prefill region runs in the
  stock mlx-lm path; the bundle runtime is opt-in.

## Method

`bench_decode.py` + `sweep.sh` (baseline + env arms, decode+prefill
tps + `ids_sha256_16` per leg) under `/root/omx`; processes run
detached via `systemd-run`/`setsid`. All legs one-at-a-time; no other
GPU jobs during the sweeps.
