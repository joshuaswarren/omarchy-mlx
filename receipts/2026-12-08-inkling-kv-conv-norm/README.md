# Inkling-2-Mini steady decode on the 16-inch M1 Max: the K and V short convs run inside the head norm

Before this change, every sliding-attention visit of an Inkling-2 decode token ran three dispatches
before attention: `InklingShortConvBF16` for K, the same kernel for V, then the Q/K/V/Rel head norm
`InklingQkvrNormSg32BF16`, which waited for both conv outputs. `InklingQkvrNormSg32KvConvBF16` runs the
two 4-tap convolutions inside the norm kernel, in the same rounding order, and writes the new K and V
conv states. Inkling-2-Mini makes 40 sliding-attention visits per decode token.

## Result

Greedy decode, 64 tokens per prompt after an evaluated prefill; the first 8 token intervals are
dropped. Both arms run in one process from one wheel: arm B sets `MLX_OMARCHY_INKLING_KV_CONV_NORM=0`,
which the patched mlx-lm reads on every call. The arms alternate in an order that rotates every
round; round 0 warms both arms and is not scored; a cell is the median of 6 rounds.

| Prompt | Run | A: fused ms/token | B: unfused ms/token | B/A |
|---|---|---|---|---|
| chat | 1 | 21.352 | 21.502 | 1.0070 |
| chat | 2 | 21.759 | 21.921 | 1.0075 |
| code | 1 | 21.360 | 21.508 | 1.0069 |
| code | 2 | 21.737 | 21.916 | 1.0082 |
| eng | 1 | 21.375 | 21.507 | 1.0062 |
| eng | 2 | 21.735 | 21.925 | 1.0088 |

- B is slower in all 36 round pairs of the two runs; the median per-round difference is 0.13 to
  0.18 ms/token.
- Tokens: every round of both arms in both runs produces the same tokens (digests
  `5b7cd87b36ab6458` chat, `0e200c619aa46e3f` code, `562158fd0c94d9c1` eng).
- Each removed dispatch saves about 2 us, close to the cost of an independent dispatch measured in
  `receipts/2026-12-08-inkling-rel-view` (1.87 to 3.76 us) rather than a dependent one (6.46 to
  8.34 us).
- Run 1 shared the host with another lane's CUDA compile (1-minute load 2.77 at the start and 3.54
  at the end; hottest sensor 75.0 C, then 99.9 C). Run 2 started only once the 1-minute load was
  below 1.5 (0.37 at the start, 1.25 at the end; hottest sensor 89.3 C, then 98.4 C).

Dispatches per decode token (`--trace`, 16 synchronous decode tokens per arm); every other kernel
count is the same in both arms:

| Kernel | A: fused | B: `MLX_OMARCHY_INKLING_KV_CONV_NORM=0` |
|---|---|---|
| `InklingShortConvBF16` | 0 | 80 |
| `InklingQkvrNormSg32BF16` | 8 | 48 |
| `InklingQkvrNormSg32KvConvBF16` | 40 | 0 |
| All kernels | 1,078 | 1,158 |

## Doctests: head against main

Release doctest builds of this head (`9828c6f`) and of main (`d084517`), run back to back in one
lab scheduler job:

| Suite | Head: cases passed | Main: cases passed |
|---|---|---|
| `omarchy_sdpa_split_tests` | 34 of 35 | 34 of 35 |
| `omarchy_fused_chain_tests` | 96 of 104 | 95 of 104 |
| `omarchy_capability_sim_tests`, 16 profiles of 23 cases | 360 of 368 | 360 of 368 |
| `omarchy_runtime_tests`, Vulkan device reopen | 1 of 1 | not run |

Blocks 18 and 19 run inside `omarchy fast::inkling_* Track A fused shaders match fallback`, which
passes at head. Head runs 20 more `sdpa_split` assertions than main (377,883 against 377,863): block
18 checks all six outputs bit for bit against the unfused ops and one dispatch, for an aligned and an
unaligned raw K/V row; block 19 checks that a zero Hq, Hkv, D or Dr raises.

Every case that fails at head also fails on main:

- `sdpa_split`: `inkling_relative_attention prefill matches the composed float32 reference`, 6 failed
  assertions at both. On this device the fused prefill route is unavailable, and the test expects
  the two settings of `MLX_OMARCHY_INKLING_REL_ATTN` to give identical bits. The largest difference
  per case is the same at head and main: 2^-7, 2^-8, 2^-7, 2^-9, 2^-7, 2^-8.
- `fused_chain`: the 8 cases that fail at head also fail on main, which fails one more (`eager q4
  decode gemv residual+norm fold f16 at width 3072`). One of them, `sdpa online rope batch2`, fails a
  different number of assertions from run to run: 8 interleaved runs per tree gave 1, 1, 2, 1, 2, 3,
  5, 5 at head and 3, 4, 6, 3, 5, 2, 2, 2 on main.
- `capability_sim`: `split-p2 dynamic fold matches the composed route per profile` fails under five
  profiles at both, a different set each run (head: `small-shared-memory`, `m1-g13-legacy`,
  `workgroup-128`, `m3-pro-g15s`, `nvidia-c16-coopmat`; main: `m1-honeykrisp-fork`,
  `small-shared-memory`, `m1-g13-legacy`, `workgroup-256`, `nvidia-c16-coopmat`). `bf16 q4 g64
  prefill routes per the profile` (`nvidia-c16-coopmat`) and `apple norm width 2560/4096 selection
  and fused-vs-composed bits` (`no-16bit-storage`) fail at both.

## Run identity

- Host: 16-inch M1 Max MacBook Pro. Vulkan device `Apple M1 Max (G13C C0)`, Borealis driver
  (`Mesa 26.3.0-devel, Borealis, derived from Honeykrisp`), Vulkan 1.4.363.
- Kernel: `Linux 7.3.0-2-20261110.1-lab-ARCH #2 SMP PREEMPT_DYNAMIC Thu Nov 12 03:29:12 UTC 2026 aarch64`.
- Firmware: OS firmware 13.5, iBoot1 `mBoot-18000.161.10`, m1n1 `1.0.0b18-g3f0fcc9d`.
- Vulkan driver package: `vulkan-aurora 1:26.3.0_devel.20261207.236187.ea19aab59df4-3`.
- Wheel: built from this PR's head, `mlx-omarchy 0.32.4.dev202612080626+9828c6f` (sha256
  `61a039d4d3ca4c8471db9808b392f2faf264b7233445922505483ada5e5b65e0`). Before any number the harness
  printed `verified=match` from `scripts/mlx_provenance.py` (`libmlx.so=sha256:d35685568e0d7bb6`).
- mlx-lm 0.32.0 with this repository's series applied by `scripts/apply-mlx-lm-patches.sh`. Its
  other dependencies (transformers 5.16.1, huggingface_hub 1.33.0, numpy 2.5.4) come from the system
  MLX install's site-packages, which follow the venv's own on `sys.path`; `mlx` and `mlx_lm` load
  from the venv.
- Model: `mlx-community/Inkling-2-Mini-4bit` snapshot `9c0e2960609ba7cb40daf92c6f7bf8ed56e1dd62`,
  `config.json` sha256 `df541505558c5dcc6b1268129b015a016850a42cda7bfb8739ec58420df9238f`.
- Each run held the GPU as one lab scheduler job.

## Commands

On the 16-inch M1 Max, with `VK_ICD_FILENAMES` set to the Borealis ICD and `HF_HUB_OFFLINE=1`, from
`receipts/2026-12-08-inkling-rel-view/` (the harness merged with #1933, unchanged):

```
# A/B in one process: arm A runs the fused op, arm B sets MLX_OMARCHY_INKLING_KV_CONV_NORM=0
python3 -u decode_steady.py --rounds 6 --tokens 64 --warm 8 --trace \
  --ab MLX_OMARCHY_INKLING_KV_CONV_NORM=0 --provenance ../../scripts/mlx_provenance.py
```

The doctests ran from Release builds (`-DMLX_BUILD_OMARCHY=ON -DMLX_BUILD_TESTS=ON
-DBUILD_SHARED_LIBS=OFF`) of this head and of main `d084517b3ae`:
`omarchy_sdpa_split_tests`, `omarchy_fused_chain_tests`, and `omarchy_capability_sim_tests` under each
of 16 profiles (`MLX_OMARCHY_ALLOW_NON_APPLE=1`), plus `omarchy_runtime_tests -tc='*reopen*'` at head.
The repeat runs `omarchy_fused_chain_tests '-tc=sdpa online rope batch2*'` 8 times per build,
alternating head and main, and counts the failed assertions.
