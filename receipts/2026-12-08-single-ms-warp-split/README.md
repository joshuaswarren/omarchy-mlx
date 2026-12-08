# Single-ms and split-ms P1 decode SDPA split by warp: correct on lavapipe, same bits and speed on the M1 Max

llvmpipe executes compute at most 16 lanes wide (`cs_type.length = MIN2(lp_native_vector_width / 32, 16)` in
`lp_state_cs.c`, Mesa 22.3.6 and 25.2.8), but lavapipe reports a subgroup size of `lp_native_vector_width / 32`,
which is 32 at the parity gate's 1024-bit width. An instrumented single-ms shader on Mesa 22.3.6 read
`gl_SubgroupSize` 32 and `gl_NumSubgroups` 8; invocations 64-79 were subgroup 4, lanes 0-15. The single-ms and
split-ms P1 kernels assigned keys and dims by subgroup ID and lane and folded a fixed four subgroup partials, so
dims 64-127 were never computed and `s_vred[sg * D + lane * 4]` wrote past the shared block.
`VK_PIPELINE_SHADER_STAGE_CREATE_REQUIRE_FULL_SUBGROUPS_BIT` did not change the layout.

Now each 32-lane warp of the invocation index owns 32 keys and 4 dims per lane, and the block max and sum fold
`gl_NumSubgroups` partials from 8 slots.

## lavapipe

| Case | Failed assertions before | Failed assertions after |
|---|---|---|
| `online decode SDPA with additive mask and sinks` (39,999), lavapipe 26.2.4 | 4,559 | 0 |
| the same, glibc malloc check 3 | 198 | 0 |
| the same, Mesa 22.3.6 (x86-64), glibc malloc check 3 | not run | 0 |
| `omarchy single_ms sdpa + inkling_gated_mul outgate fold route contract` (10), Mesa 22.3.6, malloc check 3 | not run | 0 |

The failure counts before the change vary from run to run: the kernels read uninitialized shared memory. The
lavapipe 26.2.4 runs used two earlier builds. Before: `0b6087be4c`, whose single-ms SPIR-V matches main's. After:
`9bf17da3ee`, whose single-ms SPIR-V matches this change's, and whose split-ms P1 source is this change's file.
Both SPIR-V comparisons cover both single-ms variants, byte for byte once debug info is stripped.

## Same bits and speed on the 16-inch M1 Max

`sdpa_sg_probe.py` (in this directory) runs one decode SDPA call on fixed seeded Inkling shapes (24 query heads,
8 KV heads, head dim 128, bf16, additive bf16 mask and sinks, one query row) and hashes the output. Main
`d112d3be8b6` and this change (`5dbd4e99cc6`) give the same hash in all eight legs below:

| Keys | Kernels | Output sha256, first 16 hex digits |
|---|---|---|
| 40 | `SdpaDecodeSingleMsBF16Hd128` | `563a0791debd3b2f` |
| 128 | `SdpaDecodeSingleMsBF16Hd128` | `dff3130e63691012` |
| 200 | `SdpaDecodeSingleMsBF16Hd128` | `048176683301dce5` |
| 256 | `SdpaDecodeSingleMsBF16Hd128` | `8edcb59ca500969c` |
| 300 | `SdpaDecodeSplitMsP1R3BF16Hd128`, `SdpaDecodeSplitMsP2BF16Hd128` | `3a576bb2d6eb535b` |
| 1024 | `SdpaDecodeSplitMsP1R3BF16Hd128`, `SdpaDecodeSplitMsP2BF16Hd128` | `fa7a4664dd5d9e37` |

Inkling-2-Mini-4bit greedy decode, 64 tokens per prompt after an evaluated prefill, the first 8 token intervals
dropped, 4 scored rounds per leg. The legs ran A B B A A B B A, each with its wheel pair installed into one venv;
the ms/token column is the median of the leg's 12 round-prompt values, and each prompt column is the median of
its 4 rounds:

| Leg | Arm | ms/token | chat | code | eng |
|---|---|---|---|---|---|
| 1 | A: main | 21.659 | 21.678 | 21.649 | 21.655 |
| 2 | B: warp split | 21.678 | 21.682 | 21.649 | 21.700 |
| 3 | B: warp split | 21.663 | 21.659 | 21.669 | 21.693 |
| 4 | A: main | 21.161 | 21.150 | 21.221 | 21.158 |
| 5 | A: main | 21.148 | 21.147 | 21.143 | 21.173 |
| 6 | B: warp split | 21.178 | 21.196 | 21.157 | 21.181 |
| 7 | B: warp split | 21.123 | 21.127 | 21.118 | 21.124 |
| 8 | A: main | 21.172 | 21.157 | 21.179 | 21.200 |

Both arms dropped by about 0.5 ms/token between legs 3 and 4. Within the first level, legs 2 and 3 are 0.019 and
0.004 ms/token above leg 1. Within the second, the B legs average 21.151 and the A legs 21.160 ms/token. Every
leg of both arms produces the same tokens (digests `5b7cd87b36ab6458` chat, `0e200c619aa46e3f` code,
`562158fd0c94d9c1` eng). The hottest sensor read 71.3 C before leg 1 and 100.5 C before leg 8; the 1-minute
load average was 0.51 to 2.49.

## Run identity

- Host: 16-inch M1 Max MacBook Pro. Vulkan device `Apple M1 Max (G13C C0)`, Borealis driver
  (`vulkan-aurora 1:26.3.0_devel.20261207.236187.ea19aab59df4-3`).
- Kernel: `Linux 7.3.0-2-20261110.1-lab-ARCH #2 SMP PREEMPT_DYNAMIC Thu Nov 12 03:29:12 UTC 2026 aarch64`.
- Firmware: OS firmware 13.5, iBoot1 `mBoot-18000.161.10`, m1n1 `1.0.0b18-g3f0fcc9d`.
- Wheels: `mlx-omarchy 0.32.4.dev202612081750+d112d3b` (sha256
  `451459e364c7947ba49a90e4787f2c0fbc5c3138aea1c38a3f900824189eaee9`) and `0.32.4.dev202612081754+5dbd4e9`
  (sha256 `cbfc21602f5ba915c9b5e7d9b4f08df5511e48135489d7257ff78b76940a97f7`). Each leg printed `verified=match`
  from `scripts/mlx_provenance.py` for its own wheel before any number.
- Model: `mlx-community/Inkling-2-Mini-4bit` snapshot `9c0e2960609ba7cb40daf92c6f7bf8ed56e1dd62`.
- lavapipe on the 16-inch: `vulkan-swrast 1:26.2.4-1`, `llvmpipe (LLVM 23.1.1, 1024 bits)`, no Apple GPU opened.

## Commands

On the 16-inch with `VK_ICD_FILENAMES` set to the Borealis ICD and `HF_HUB_OFFLINE=1`, per leg, after installing
that leg's wheel pair:

```
python3 -u sdpa_sg_probe.py
python3 -u ../2026-12-08-inkling-rel-view/decode_steady.py --rounds 4 --tokens 64 --warm 8 \
  --provenance ../../scripts/mlx_provenance.py
```

lavapipe:

```
VK_DRIVER_FILES=<lvp_icd.json> LP_NATIVE_VECTOR_WIDTH=1024 MLX_OMARCHY_ALLOW_NON_APPLE=1 \
  omarchy_sdpa_split_tests '-tc=online decode SDPA with additive mask and sinks*'
# malloc check: LD_PRELOAD=<libc_malloc_debug.so> GLIBC_TUNABLES=glibc.malloc.check=3
```
