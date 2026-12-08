# Inkling rel-logit mask folded into the single-ms decode SDPA, and single-ms split by warp

Inkling-2-Mini runs `InklingRelLogitsMask2DBF16` 48 times per decode token, and each mask feeds one
attention call. This change computes the mask inside the single-ms decode SDPA kernel
(`SdpaDecodeSingleMsRelFoldBF16Hd128`, or `SdpaDecodeSingleMsOutgateRelFoldBF16Hd128` with the
out-gate epilogue) for one-token decode at 256 keys or fewer, so the mask dispatch goes away there.
The single-ms and split-ms P1 decode SDPA kernels also split their work by 32-lane warps of the
invocation index instead of by subgroup: lavapipe runs their 128-wide workgroups as eight 16-lane
subgroups, and the subgroup split corrupted the heap on the CI parity gate.

## The fold is bit-exact and removes the mask dispatch (16-inch M1 Max)

`sdpa rel-mask fold is bit-exact and drops the mask dispatch` passes all 6,165 of its assertions. It
compares `MLX_OMARCHY_SDPA_REL_MASK=1` with `0` bit for bit for the plain and the out-gated kernel,
a rotated cache, a sliding window, a query start before the last key, two key blocks and Dr=6. For
each it checks that the fold runs one dispatch fewer and that its last dispatch is the fold kernel.
At 300 keys, with single-ms off, and with a second handle on the mask, the planned mask replays: the
dispatch count and the bits match the run without the fold.

Doctests from one Release build of this change, with the fold on (the default) and off
(`MLX_OMARCHY_SDPA_REL_MASK=0`):

| Suite | Fold on: cases passed | Fold off: cases passed |
|---|---|---|
| `omarchy_fused_chain_tests` | 99 of 106 | 98 of 106 |
| `omarchy_sdpa_split_tests` | 34 of 35 | 34 of 35 |
| `omarchy_capability_sim_tests`, 16 profiles of 24 cases | 378 of 384 | not run |
| `omarchy_runtime_tests`, Vulkan device reopen | 1 of 1 | not run |

Every case that fails with the fold on also fails with it off, and failed in the same suites at
this PR's first head (`0b6087be4c`, before the warp split):

- `fused_chain`: the off run fails one more case, `sdpa online rope batch2: keys-direct window,
  per-row dispatch, bit-exact`, which fails a different number of assertions from run to run
  (`receipts/2026-12-08-inkling-kv-direct`).
- `sdpa_split`: `inkling_relative_attention prefill matches the composed float32 reference`, 6
  failed assertions in both runs.
- `capability_sim`: `split-p2 dynamic fold matches the composed route per profile` fails under three
  profiles (`workgroup-256`, `workgroup-128`, `m3-g15g`), a different set each run.
  `bf16 q4 g64 prefill routes per the profile` (`nvidia-c16-coopmat`) and `apple norm width
  2560/4096 selection and fused-vs-composed bits` (`no-16bit-storage`) fail in every run.

## The warp split on lavapipe

llvmpipe executes compute at most 16 lanes wide (`cs_type.length = MIN2(lp_native_vector_width /
32, 16)` in `lp_state_cs.c`, Mesa 22.3.6 and 25.2.8), but lavapipe reports a subgroup size of
`lp_native_vector_width / 32`, which is 32 at the gate's 1024-bit width. An instrumented single-ms
shader on Mesa 22.3.6 read `gl_SubgroupSize` 32 and `gl_NumSubgroups` 8; invocations 64-79 were
subgroup 4, lanes 0-15. The kernels assigned keys and dims by subgroup ID and lane and folded a
fixed four subgroup partials, so dims 64-127 were never computed and `s_vred[sg * D + lane * 4]`
wrote past the shared block. `VK_PIPELINE_SHADER_STAGE_CREATE_REQUIRE_FULL_SUBGROUPS_BIT` did not
change the layout.

Now each 32-lane warp of the invocation index owns 32 keys and 4 dims per lane, and the block max
and sum fold `gl_NumSubgroups` partials from 8 slots. On four full 32-lane subgroups each warp owns
the same keys and dims as before, and the sums add in the same order.

lavapipe 26.2.4 (LLVM 23.1.1, 1024-bit vectors) on the CPU of the 16-inch M1 Max:

| Case | Failed assertions before | Failed assertions after |
|---|---|---|
| `sdpa rel-mask fold is bit-exact and drops the mask dispatch` (6,165) | 1,702 | 0 |
| the same, glibc malloc check 3 | 2,498 | 0 |
| `online decode SDPA with additive mask and sinks` (39,999) | 4,559 | 0 |
| the same, glibc malloc check 3 | 198 | 0 |

The failure counts before the change vary from run to run: the kernels read uninitialized shared
memory. On Mesa 22.3.6 (x86-64) with glibc malloc check 3, both cases pass after the change, and
`fused_parity_gate.py run` passes 10 of its 11 cases. The eleventh, `sdpa-online-rope-outgate`,
fails there before and after this change: its kernel reduces with `subgroupShuffleDown(v, 16)`,
which has no partner lane at 16 lanes. On the CI runner's Mesa 25.2.8 all 11 cases pass.

## The warp split computes the same bits on the M1 Max

`sdpa_sg_probe.py` (in this directory) runs one decode SDPA call on fixed seeded Inkling shapes (24
query heads, 8 KV heads, head dim 128, bf16, additive bf16 mask and sinks, one query row) and hashes
the output. It ran on the 16-inch M1 Max before the warp split (`0b6087be4c`) and after it
(`9bf17da3ee`):

| Keys | Kernels | Output sha256, first 16 hex digits, before and after | Before: median us per call | After: median us per call |
|---|---|---|---|---|
| 40 | `SdpaDecodeSingleMsBF16Hd128` | `563a0791debd3b2f` | 214.8 | 218.5 |
| 128 | `SdpaDecodeSingleMsBF16Hd128` | `dff3130e63691012` | 217.3 | 222.7 |
| 200 | `SdpaDecodeSingleMsBF16Hd128` | `048176683301dce5` | 242.2 | 242.1 |
| 256 | `SdpaDecodeSingleMsBF16Hd128` | `8edcb59ca500969c` | 244.9 | 249.6 |
| 300 | `SdpaDecodeSplitMsP1R3BF16Hd128`, `SdpaDecodeSplitMsP2BF16Hd128` | `3a576bb2d6eb535b` | 266.0 | 276.3 |
| 1024 | `SdpaDecodeSplitMsP1R3BF16Hd128`, `SdpaDecodeSplitMsP2BF16Hd128` | `fa7a4664dd5d9e37` | 269.0 | 281.7 |

The hashes match for every key count. A call is one synchronous eval, 300 timed after 20 warm-up
calls; submission and the wait take most of its time. The run before the change started at a
1-minute load of 0.35 and 71.2 C, the run after it at 1.33 and 75.2 C.

## Run identity

- Host: 16-inch M1 Max MacBook Pro. Vulkan device `Apple M1 Max (G13C C0)`, Borealis driver
  (`vulkan-aurora 1:26.3.0_devel.20261207.236187.ea19aab59df4-3`).
- Kernel: `Linux 7.3.0-2-20261110.1-lab-ARCH #2 SMP PREEMPT_DYNAMIC Thu Nov 12 03:29:12 UTC 2026 aarch64`.
- Firmware: OS firmware 13.5, iBoot1 `mBoot-18000.161.10`, m1n1 `1.0.0b18-g3f0fcc9d`.
- Source: this PR's commits on main `1f970ed1e38` (head `9bf17da3ee`, before the rebase onto main
  `984122705f0`) and the PR's first head `0b6087be4c`.
- lavapipe on the 16-inch: `vulkan-swrast 1:26.2.4-1`, `llvmpipe (LLVM 23.1.1, 1024 bits)`, no Apple
  GPU opened (`VK_DRIVER_FILES` names the lavapipe ICD alone).

## Commands

Release doctest builds (`-DMLX_BUILD_OMARCHY=ON -DMLX_BUILD_TESTS=ON -DBUILD_SHARED_LIBS=OFF`), on
the 16-inch with `VK_ICD_FILENAMES` set to the Borealis ICD:

```
omarchy_fused_chain_tests '-tc=sdpa rel-mask fold*'
omarchy_fused_chain_tests                                    # fold on
MLX_OMARCHY_SDPA_REL_MASK=0 omarchy_fused_chain_tests       # fold off
omarchy_sdpa_split_tests
MLX_OMARCHY_SDPA_REL_MASK=0 omarchy_sdpa_split_tests
MLX_OMARCHY_ALLOW_NON_APPLE=1 omarchy_capability_sim_tests <profile>   # 16 profiles
omarchy_runtime_tests '-tc=*reopen*'
```

The probe, from this directory, with the wheel of each build installed in turn:

```
python3 -u sdpa_sg_probe.py
```

lavapipe:

```
VK_DRIVER_FILES=<lvp_icd.json> LP_NATIVE_VECTOR_WIDTH=1024 MLX_OMARCHY_ALLOW_NON_APPLE=1 \
  omarchy_fused_chain_tests '-tc=sdpa rel-mask fold*'
VK_DRIVER_FILES=<lvp_icd.json> LP_NATIVE_VECTOR_WIDTH=1024 MLX_OMARCHY_ALLOW_NON_APPLE=1 \
  omarchy_sdpa_split_tests '-tc=online decode SDPA with additive mask and sinks*'
# malloc check: LD_PRELOAD=<libc_malloc_debug.so> GLIBC_TUNABLES=glibc.malloc.check=3
python3 scripts/ci/fused_parity_gate.py run --build .work/build-lvp --budget 300
```
