# G13G (base M1) gather_qmm fp4 lanes A/B — 2026-12-05

Host: lab M1 13" (G13G), Asahi/Borealis Vulkan, kernel 7.3.0-6-1-ARCH
Source: 6313140cd (branch w7t/mxfp4-g4-lanes), wheel
  mlx_omarchy-0.32.4.dev202612051204+6313140cd-cp314-cp314-linux_aarch64.whl
Qualification:
- Hardware: lab 13-inch MacBook Pro M1 (G13G), 16 GB, Omarchy (Arch ARM),
  kernel 7.3.0-6-1-ARCH, Asahi Vulkan ICD (asahi_icd.aarch64.json;
  packaged Honeykrisp ICD reports no supported device on this part).
- Wheel provenance: pip metadata version
  0.32.4.dev202612051204+6313140cd, local segment == source commit.
- Procedure: synthetic gather_qmm MoE decode shapes (E=128, x (I,1,K)
  bf16, lhs=arange(I), rhs = 8 experts/token drawn from a 16-expert pool
  so pass-1 group_table dedup hits cnt>1), 3 warmup + 8 timed evals each
  arm, median reported, /tmp/m1-gpu.lock held for the whole run, arms
  interleaved by per-process env. Timing noise on this box is high
  (occasional 2-10x outliers from co-tenant load); medians tracked mins.
- Reproduce: bench_g4.py / bench_nv.py harnesses (kept off-repo with the
  lane notes): mx.gather_qmm(x, qw, qs, transpose=True, group_size=32|16,
  bits=4, mode="mxfp4"|"nvfp4", lhs_indices, rhs_indices,
  sorted_indices=True); arms steered by
  MLX_OMARCHY_GATHER_MXFP4_LANES / _GROUP4_LANES and
  MLX_OMARCHY_GATHER_NVFP4_LANES / _GROUP4_LANES = 8|16|32.
  Default-resolution check ran with all four envs unset.

## Measured (median us/dispatch)

### mxfp4 direct gather (index_count < 16), I=8 K=2048 N=768
| arm | med | note |
|---|---|---|
| lanes-16 | 374 | sha 10555784889837566300 |
| lanes-8  | 410 | same sha |
| W2 (=32) | 685 | same sha |
Default-on lanes-16 now resolves 294us in a quiet window (-57% vs W2 med).

### mxfp4 Group4 (16 <= index_count <= 128), K=2048 N=768
| arm | I=64 | I=128 | I=32 |
|---|---|---|---|
| lanes-8  | 728 | - | - |
| lanes-16 | 845 | 1434 | 269 |
| W2 (=32) | 1618 | 1592 | 267 |
lanes-8 default on G13G: -55% at I64 (quiet-window default run: 645us).

### nvfp4 Group4, I=64 K=2048 N=768
| arm | med | sha |
|---|---|---|
| lanes-8  | 782 | 17662009145583974833 |
| lanes-16 | 3987 | loses badly |
| W2 (=32) | 1635 | 11310087081628142407 |
lanes-8 default on G13G (quiet window: 656us, -60%).

### nvfp4 direct, I=8 K=2048 N=768
| arm | med |
|---|---|
| lanes-8 | 505 |
| W2 (=32) | 387 |
Lanes LOSE on the nvfp4 direct site on G13G -> default stays W2.

## Contrast with G13C (M1 Max, same build, prior day)
mxfp4 Group4 lanes are slower than W2 on G13C (337-465us vs 316-403us)
while faster on G13G — register pressure vs bandwidth balance differs
between the parts, so the Group4 lanes default is G13G-only.

## G13C control (same branch, jw16)
mxfp4 G4 lanes vs W2 measured on M1 Max — W2 wins; G13C keeps W2 default.
