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
  4-pair ABBA = 8 interleaved legs (A B B A A B B A), one process per leg;
  the metric is the greedy `ids_sha256_16` digest plus decode/prefill tok/s.
- Models: SiddhJagani/Qwen3.8-2B-mlx-4Bit,
  mlx-community/Qwen3-4B-Instruct-2507-4bit, mlx-community/Qwen3.5-9B-MLX-4bit
  (all into the fresh HF cache on the Mac).

## recur32 mode 1 (the admission)

Qwen3.8-2B-4bit, 512-token raw prompt, pf512 medians (8 legs per arm):

| | default (mode 0) | mode 1 |
|---|---|---|
| pf512, 8 interleaved legs | 548.2 tok/s | 559.4 (**+2.0%**, every B leg above every A leg, 8/8) |
| pf2048, 8 interleaved legs | 542.2 tok/s | 557.4 (**+2.8%**, every B leg above every A leg, 8/8) |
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
- pf2048 (Qwen3.8-2B-4bit, 8 legs): pf 542.2 -> 557.4 (**+2.8%**, every B
  leg above every A leg), decode flat, ids `2311307591f5338f` identical on
  all 8 legs — the same digest the pf2048 default produces.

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

## Disposition

- Admit G13S to the maskless recur32 mode-1 clause (this change).
- batch-work: keep {10000} (re-validated, receipt-only).
- QMM: keep capability default (receipt-only).
