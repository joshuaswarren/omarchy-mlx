# G13G (base M1) gather_qmm fp4 lanes A/B — 2026-12-05

Host: lab M1 13" (G13G), Asahi/Borealis Vulkan, kernel 7.3.0-6-1-ARCH
Source: 6313140cd (branch mxfp4-g4-lanes), wheel
  mlx_omarchy-0.32.4.dev202612051204+6313140cd-cp314-cp314-linux_aarch64.whl
Qualification:
- Hardware: lab 13-inch MacBook Pro M1 (G13G), 16 GB, Omarchy (Arch ARM),
  kernel 7.3.0-6-1-ARCH, mesa-aurora/vulkan-aurora
  1:26.3.0_devel.20261201.234660.a47a8a6766b-1 (Asahi Vulkan ICD,
  asahi_icd.aarch64.json, libvulkan_asahi build 1650fc1a33;
  packaged Honeykrisp ICD reports no supported device on this part).
  Build identity: wheel built on a lab M1 Max (G13C) from the listed
  source commit via scripts/build-wheel.sh.
- Wheel provenance: pip metadata version
  0.32.4.dev202612051204+6313140cd, local segment == source commit.
- Procedure: synthetic gather_qmm MoE decode shapes (E=128, x (I,1,K)
  bf16, lhs=arange(I), rhs = 8 experts/token drawn from a 16-expert pool
  so pass-1 group_table dedup hits cnt>1), 3 warmup + 8 timed evals each
  arm, median reported, the machine's GPU-advisory lock held for the whole run, arms
  interleaved by per-process env. Timing noise on this box is high
  (occasional 2-10x outliers from co-tenant load); medians tracked mins.
- Reproduce: two short throwaway benchmark scripts (mxfp4 and nvfp4
  variants) kept off-repo. Core call:
      mx.gather_qmm(x, qw, qs, transpose=True, group_size=GS, bits=4,
                    mode=MODE, lhs_indices=lhs, rhs_indices=rhs,
                    sorted_indices=True)
  Exact arm invocations (per process):
      # mxfp4 Group4 band
      MLX_OMARCHY_GATHER_MXFP4_GROUP4_LANES={8|16|32} I=64 K=2048 N=768 \
          python3 <mxfp4 harness>
      # mxfp4 direct band
      MLX_OMARCHY_GATHER_MXFP4_LANES={8|16|32} I=8 K=2048 N=768 \
          python3 <mxfp4 harness>
      # nvfp4 Group4 band
      MLX_OMARCHY_GATHER_NVFP4_GROUP4_LANES={8|16|32} I=64 K=2048 N=768 \
          python3 <nvfp4 harness>
      # nvfp4 direct band
      MLX_OMARCHY_GATHER_NVFP4_LANES={8|16|32} I=8 K=2048 N=768 \
          python3 <nvfp4 harness>
      # default-resolution run: all four envs unset, same four commands.
  Each arm ran under the machine's GPU-advisory lock with the GPU
  otherwise idle.
- Dispatch-trace evidence: TEST_CASE "gather_qmm fp4 Group4 lanes
  kernels match a host reference in the 16-128 index band" asserts
  omarchy::trace::counters().last_dispatched_kernel per forced arm —
  GatherQmmMxfp4Group4L8S8BF16 / L16S8BF16 / Mxfp4W2Group4BF16 and
  GatherQmmNvfp4Group4L8S8BF16 / L16S8BF16 / Nvfp4W2Group4BF16 each
  observed at index_count=64 — 56/56 assertions pass on a lab M1 Max
  (G13C) at this head. On G13G the default-resolution run reproduced
  each site's intended kernel's output sha (mxfp4 G4 lanes-8 arm sha
  7216836585977209437, nvfp4 G4 lanes-8 arm sha 17662009145583974833).
- Device reopen: every timed arm ran in a fresh python3 process;
  the device was reopened 12+ times across the sweep plus the
  default-resolution pass, all clean (no init failures, no NaN,
  output sums stable across opens).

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

## G13C control (same branch, a lab M1 Max (G13C))
mxfp4 G4 lanes vs W2 measured on M1 Max — W2 wins; G13C keeps W2 default.
