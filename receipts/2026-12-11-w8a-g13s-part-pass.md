# w8A: G13S (Apple M1 Pro) part pass — recur32 mode 1 admission, batch-work and QMM re-validation

Date: 2026-12-11. Lane: w8A. Author-Model: zai/glm-5.3-flash.

## Change

`gdn_recur32_default_mode`: maskless GDN prefill on G13S takes mode 1
(`GatedDeltaPrefillRecur32BF16`, per-token subgroup recurrence, T >= 64),
joining the proven G14C / G16G / G13G / G13C / G17P admission. Masked G13
prefill keeps its existing mode 2; T < 64 stays on the chunked/exact path.
`MLX_OMARCHY_GDN_RECUR32` override unchanged.

The other two Wave-2 levers were re-validated on the same real part and are
deliberately left as shipped (see "batch-work" and "QMM" below) — receipt-only
for both.

## Hardware / software

- Board: Apple MacBook Pro (14-inch, M1 Pro, 2021), MacLab V2 host `m1-pro`
  (`apple,j314s` / `apple,t6000`, 10 CPU / 16 GPU cores, 15 GiB usable RAM).
- Kernel: 7.3.0-11-1-ARCH (the lab's known-good for this Mac).
- Mesa: mesa-aurora 1:26.3.0_devel.20261208.236031.78d870ebcc3-1 (Borealis
  `78d870ebcc3`, omarchy-platform-apple-silicon), system `asahi_icd.aarch64.json`.
- Vulkan capability (vulkaninfo, device `Apple M1 Pro (G13S C0)`):
  Vulkan 1.4.363; `subgroupSize` 32 (min = max = 32);
  `VK_KHR_cooperative_matrix` true with `shaderBFloat16CooperativeMatrix` true
  and `shaderFloat8CooperativeMatrix` true; `subgroupSizeControl` true.
- `/dev/accel/accel0` present (ANE node bound at boot: `ane 285c04000.ane:
  loaded ane`); see "ANE" below.
- Wheel: release `0.32.4.dev202612120109+f7c556d0e36fd5ab80515633997d1e6257d31e66`
  (main tip `f7c556d0e` — includes #2177, #2182, #2183, #2187), sha256
  `86ba5177ec304835cbbf64da6587cf2c5c4e081ca24c61df19049c79f4c486eb`,
  provenance-pinned per leg via `bench_decode.py --wheel`.
- mlx-lm: vendored patched 0.31.3 (`scripts/apply-mlx-lm-patches.sh`).
- Harness: `scripts/bench_decode.py` — `--temp 0 --seed 0 --tokens 64
  --raw-prompt`, `MLX_OMARCHY_DEFER_TOKENS=0`, `HF_HUB_OFFLINE=1`.
  4-pair ABBA = 8 interleaved legs (4 per arm, order A B B A A B B A), one
  process per leg; the gate is the greedy `ids_sha256_16` digest, identical
  on every leg; decode/prefill tok/s per leg are in "Raw legs" below.
- Models: SiddhJagani/Qwen3.8-2B-mlx-4Bit,
  mlx-community/Qwen3-4B-Instruct-2507-4bit, mlx-community/Qwen3.5-9B-MLX-4bit
  (all into the fresh HF cache on the Mac).

## recur32 mode 1 (the admission)

Qwen3.8-2B-4bit, 512-token raw prompt, pf512 medians (4 legs per arm, 8
interleaved legs):

| | default (mode 0) | mode 1 |
|---|---|---|
| pf512, 8 interleaved legs | 548.14 tok/s (med of 4) | 559.58 (**+2.08%**, every B leg above every A leg) |
| pf2048, 8 interleaved legs | 541.97 | 557.28 (**+2.83%**) |
| decode guard (64 tok) | 74.7 | 74.7 (flat) |

- Greedy ids `05eeda285771596e` on **every leg of every arm of every phase**
  of this pass that used the pf512 prompt (batch-work included) — the same
  digest the platform default produces.
- pf2048 parity: see "pf2048" below.
- Second model, Qwen3-4B-4bit pf512: **pf-neutral** (251.1 vs 251.1, +-0.1%),
  decode flat, ids `b0f439de154a5760` identical on all 8 legs.
- Third model, Qwen3.5-9B-4bit pf512 (the model whose tokens flipped under
  recur32 on G13G — the H392 caveat): pf 132.4 -> 133.7 (**+1.2%**, every B
  leg above every A leg), decode flat, ids `641e47f8401b14c7` identical on
  all 8 legs — **no flip on G13S**.
- pf2048 (Qwen3.8-2B-4bit, 8 legs): pf 541.97 -> 557.28 (**+2.83%**, every B
  leg above every A leg), decode flat, ids `2311307591f5338f` identical on
  all 8 legs — the same digest the pf2048 default produces.

## Raw legs

Every leg line below is the verbatim bench output (LEG|pair-arm-index|arm|
dec=decode tok/s|pf=prefill512 tok/s|ids=ids_sha256_16); the leg order is
the run order. Job logs on the lab: j1212-120914-5b70 (batch-work),
j1212-121810-e8ff (recur512), j1212-123116-d1b4 (recur4b),
j1212-123117-254f (qmm2048), j1212-122554-acba (qmm512),
j1212-124012-369e (recur4b + recur9b parity, after the model downloads),
j1212-125655-425a (recur2048).

### recur512 — Qwen3.8-2B-4bit, mode 0 vs mode 1, ids 05eeda285771596e on all 8

| leg | arm | dec | pf512 |
|---|---|---|---|
| pair1-A-0 | default | 74.6620 | 548.2170 |
| pair1-B-1 | mode 1 | 74.8163 | 558.4211 |
| pair2-B-2 | mode 1 | 74.7572 | 562.4438 |
| pair2-A-3 | default | 74.8229 | 548.9164 |
| pair3-A-4 | default | 74.2291 | 546.1371 |
| pair3-B-5 | mode 1 | 74.6395 | 558.8034 |
| pair4-B-6 | mode 1 | 74.7404 | 560.3616 |
| pair4-A-7 | default | 74.8403 | 548.0603 |

### recur2048 — Qwen3.8-2B-4bit, mode 0 vs mode 1, ids 2311307591f5338f on all 8

| leg | arm | dec | pf2048 |
|---|---|---|---|
| pair1-A-0 | default | 74.4273 | 538.4443 |
| pair1-B-1 | mode 1 | 74.5165 | 557.1947 |
| pair2-B-2 | mode 1 | 74.7066 | 557.3736 |
| pair2-A-3 | default | 74.6661 | 542.1721 |
| pair3-A-4 | default | 74.6063 | 541.7713 |
| pair3-B-5 | mode 1 | 74.5888 | 556.0379 |
| pair4-B-6 | mode 1 | 74.5526 | 557.5910 |
| pair4-A-7 | default | 74.5863 | 543.2133 |

### recur parity — Qwen3-4B-4bit pf512, ids b0f439de154a5760 on all 8

| leg | arm | dec | pf512 |
|---|---|---|---|
| pair1-A-0 | default | 43.3396 | 251.5809 |
| pair1-B-1 | mode 1 | 43.6285 | 251.3411 |
| pair2-B-2 | mode 1 | 43.5956 | 251.2211 |
| pair2-A-3 | default | 43.6358 | 251.1328 |
| pair3-A-4 | default | 43.5353 | 251.1106 |
| pair3-B-5 | mode 1 | 43.5654 | 251.0796 |
| pair4-B-6 | mode 1 | 43.5258 | 251.1236 |
| pair4-A-7 | default | 43.4290 | 251.0225 |

### recur parity — Qwen3.5-9B-4bit pf512, ids 641e47f8401b14c7 on all 8

| leg | arm | dec | pf512 |
|---|---|---|---|
| pair1-A-0 | default | 25.3860 | 132.4449 |
| pair1-B-1 | mode 1 | 25.3761 | 133.8571 |
| pair2-B-2 | mode 1 | 25.3832 | 134.2271 |
| pair2-A-3 | default | 25.3680 | 132.8413 |
| pair3-A-4 | default | 25.4243 | 132.5297 |
| pair3-B-5 | mode 1 | 25.3695 | 133.7497 |
| pair4-B-6 | mode 1 | 25.3652 | 134.3725 |
| pair4-A-7 | default | 25.4149 | 132.3640 |

### batch-work — Qwen3.8-2B-4bit pf512, 16 A legs + 4 B legs per arm, ids 05eeda285771596e on all 32

Arm A = the shipped row (env unset). B arms set `MLX_OMARCHY_BATCH_WORK`.
Per-leg order within each ABBA: A B B A A B B A.

| arm | B dec legs | B pf legs | A dec (16 legs) | A pf (16 legs) |
|---|---|---|---|---|
| row 10000 (A) | — | — | 74.8648 74.7624 74.4015 74.8095 75.2373 74.8816 74.9106 74.9150 75.0282 74.8950 74.9582 74.5102 74.7426 75.0559 74.7422 74.9483 | 546.9781 547.1043 547.6153 547.2235 548.0450 548.1788 547.1731 546.2934 545.8535 546.3022 546.8186 547.2242 547.6021 548.8440 547.0285 547.5574 |
| 5000 | 74.9779 75.0995 74.9768 74.9013 | 533.7166 534.8930 536.5014 536.3803 | | |
| 15000 | 73.3179 72.9215 73.4773 73.0974 | 553.9490 552.3045 553.4727 554.1604 | | |
| 20000 | 69.8808 71.8169 71.6242 71.6452 | 556.7268 558.9638 558.2750 558.3121 | | |
| 40000 | 71.5882 71.8874 71.7434 71.6931 | 519.5671 517.2884 515.2888 518.8353 | | |

Medians: decode 74.90 (A) / 74.98 / 73.21 / 71.73 / 71.72; pf512 547.20 /
535.64 / 553.71 / 558.29 / 518.06.

### QMM — Qwen3.8-2B-4bit, rows32 vs default, ids on all legs

pf512, ids 05eeda285771596e: A 74.5734/545.7069, 74.9916/547.7018,
73.6376/546.4978, 74.9252/547.3394; B 74.8631/544.1951, 74.8471/548.6938,
74.9741/547.1854, 74.8704/547.2966. pf2048, ids 2311307591f5338f:
A 74.5128/540.3400, 74.6700/541.9931, 74.3973/542.8506, 74.5267/542.5316;
B 74.6091/543.2715, 74.6306/542.5240, 74.4998/541.8039, 74.5547/542.4517.

## batch-work: keep the shipped row {10000}

G13S has had a calibrated `kBatchWorkCalibration` row since
receipts/2026-11-13-batch-work-g13s-g14g-g16s-g17p (decode budget 10000,
picked by the submission-tail rule). The current main wheel re-measures the
same lever (env-proxied doses, Qwen3.8-2B-4bit pf512, 8 legs per arm,
ids `05eeda285771596e` identical on all 32 legs):

| arm | decode tok/s (med) | prefill512 tok/s (med) |
|---|---|---|
| row 10000 (A, shipped) | 74.9 | 547.2 |
| 5000 | 75.0 (+0.1%, wash) | 534.9 (−2.2%) |
| 15000 | 73.3 (−2.0%) | 553.7 (+1.2%) |
| 20000 | 71.7 (−4.2%) | 558.3 (+2.0%) |
| 40000 | 71.7 (−4.2%) | 518.6 (−5.4%) |

Decode is fastest at the shipped 10000 (5000 is a wash) and regresses
monotonically past it; the pf +1.2-2.0% at 15000/20000 never pays for its
decode loss on this decode-heavy 2B workload. A prefill-split row
{10000, 15000} would trade nothing measurable (+1.2% pf inside the 0-3%
prefill noise band of docs/BENCHMARKS.md), so the row stays as shipped.

## QMM: keep the capability default (rows32 neutral)

`MLX_OMARCHY_QMM_COOPMAT_ROWS=32` (the tile that wins on G17S, #2187-series)
measured neutral on G13S at both prompt lengths — Qwen3.8-2B-4bit, ids
identical on all legs:

| | default | rows32 |
|---|---|---|
| pf512, 8 legs | 547.0 | 547.2 (+0.04%, flat) |
| pf2048, 8 legs | 542.5 | 542.5 (flat) |

The capability-admitted route stays; no G13S row is added to
`qmm_prefill_select.h`.

## ANE

`/dev/accel/accel0` is present and bound on the Omarchy kernel (7.3.0-11):
`ane 285c04000.ane: DART containment armed: 0`, `[drm] Initialized ane 1.0.0
for 285c04000.ane on minor 0`. Device-tree identity:
`/proc/device-tree/soc/ane@285c04000`, `compatible = "apple,t6000-ane"` —
the M1-family ANE block; power domains `ane_sys` / `ane_set1` / `ane_set3`
are managed by the same driver that serves the accel node.

omarchy-ane note: `libane`'s `ane_dev_id_table` (the ABI-3 GET_CAPS path)
carries T8122 / T6041 / T6050 / T8142 only, so there is no T6000 row — but
that table is the T6021-family GET_CAPS enumeration and this node binds
through the kernel `ane` driver (DRM 1.0.0) directly; whether a T6000 row
belongs there depends on the DRM version major this node reports, which
needs an on-Mac libane probe (`is_ane_device` handshake) and is left as a
follow-up rather than shipped unverified.

## Route verification

The +diag build of the same commit
(`mlx_omarchy-0.32.4.dev202612120321+diag.f7c556d0e-cp314`) compiles
`GatedDeltaPrefillRecur32BF16` (kernel-table index 465 of 1476). With the
mode-1 env forced on the diag wheel, the pf512 leg reproduces the
admission's signature on 32-token runs: prefill 460.1 -> 473.8 tok/s
(+3.0%), greedy ids `ba79a226c51f416c` identical to the default leg.
The profiler's dispatch stream does not attribute custom kernel names on
this driver build (checked with `MLX_OMARCHY_GPU_PROFILE_DISPATCH=1`;
elementwise ops carry `p` names, the GDN fast kernels do not surface in the
`p`/`op` fields), so the dispatch-level route claim rests on the env
selecting mode 1 by construction — `MLX_OMARCHY_GDN_RECUR32` overrides the
same `gdn_recur32_default_mode` result the shipped admission widens — plus
the route-specific perf and parity signature above. (w80's G17S admissions
shipped on the same env-forces-the-path argument.)

## Changed-wheel check (post-review, job j1212-153716-bad4)

Release wheel built at this head on m1-pro
(`0.32.4.dev202612120540+ffbc8fa33`, the admission compiled in, no env in
the build), installed into the bench venv, Qwen3.8-2B-4bit pf512, 4-pair
ABBA, A = `MLX_OMARCHY_GDN_RECUR32` unset (the shipped default), B = forced
`MLX_OMARCHY_GDN_RECUR32=0`:

| leg | arm | dec | pf512 |
|---|---|---|---|
| pair1-A-0 | default-unset | 74.8392 | 559.6406 |
| pair1-B-1 | forced-off | 74.8672 | 547.4258 |
| pair2-B-2 | forced-off | 74.6774 | 547.5138 |
| pair2-A-3 | default-unset | 74.7413 | 559.8818 |
| pair3-A-4 | default-unset | 74.6139 | 559.5902 |
| pair3-B-5 | forced-off | 74.9871 | 548.1962 |
| pair4-B-6 | forced-off | 74.8152 | 547.8540 |
| pair4-A-7 | default-unset | 74.6776 | 562.1427 |

Unset med 559.76 vs forced-off med 547.68 (+2.21%): the shipped default on
the changed wheel takes the mode-1 route (the 559-class pf512 the forced-env
arms measured pre-admission) and `=0` reverts to the mode-0 route
(548-class). Every default leg above every forced-off leg; ids
`05eeda285771596e` identical on all 8 legs; decode flat. This closes the
"tested forced mode 1 on a pre-admission wheel only" gap.

## Disposition

- Admit G13S to the maskless recur32 mode-1 clause (this change).
- batch-work: keep {10000} (re-validated, receipt-only).
- QMM: keep capability default (receipt-only).
