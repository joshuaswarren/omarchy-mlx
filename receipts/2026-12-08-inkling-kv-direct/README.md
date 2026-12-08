# Inkling-2-Mini steady decode on the 16-inch M1 Max: the head norm stores K and V into the cache

Before this change, every attention visit of an Inkling-2 decode token wrote its new K and V rows
twice. The Q/K/V/Rel head norm (`InklingQkvrNormSg32KvConvBF16`, or `InklingQkvrNormSg32BF16` on
the layers without the K/V short conv) stored them in scratch buffers, and then `SliceUpdatePairU128`
pasted both rows into the two KV caches. The norm kernel now stores each kv head's row straight into
the cache windows, and the paste dispatch goes away. Inkling-2-Mini makes 48 attention visits per
decode token.

## Result

Greedy decode, 64 tokens per prompt after an evaluated prefill; the first 8 token intervals are
dropped. Both arms run in one process from one wheel: arm B sets `MLX_OMARCHY_KV_DIRECT=0`, which
the planner reads on every eval, so arm B pastes the rows with `SliceUpdatePairU128` as before. The
arms alternate in an order that rotates every round; round 0 warms both arms and is not scored; a
cell is the median of 6 rounds.

| Prompt | Run | A: direct ms/token | B: paste ms/token | B/A |
|---|---|---|---|---|
| chat | 1 | 21.775 | 21.814 | 1.0018 |
| chat | 2 | 21.748 | 21.792 | 1.0020 |
| code | 1 | 21.758 | 21.843 | 1.0039 |
| code | 2 | 21.742 | 21.784 | 1.0019 |
| eng | 1 | 21.762 | 21.811 | 1.0022 |
| eng | 2 | 21.742 | 21.814 | 1.0033 |

- B is slower in 31 of the 36 round pairs of the two runs; the median per-round difference is
  0.0545 ms/token in run 1 and 0.0425 ms/token in run 2.
- Each removed dispatch saves about 1 us, less than the 1.87 to 3.76 us an independent dispatch
  cost in `receipts/2026-12-08-inkling-rel-view`.
- Tokens: every round of both arms in both runs produces the same tokens (digests
  `5b7cd87b36ab6458` chat, `0e200c619aa46e3f` code, `562158fd0c94d9c1` eng), the digests of
  `receipts/2026-12-08-inkling-kv-conv-norm`.
- Run 1: 1-minute load 1.01 at the start and 1.98 at the end; hottest sensor 71.0 C, then 88.7 C.
  Run 2: load 0.76, then 1.55; hottest sensor 74.7 C, then 97.2 C.

Dispatches per decode token (`--trace`, 16 synchronous decode tokens per arm, the same in both
runs); every other kernel count is the same in both arms, and arm A runs no copy kernel, so both
caches are written in place:

| Kernel | A: direct | B: `MLX_OMARCHY_KV_DIRECT=0` |
|---|---|---|
| `SliceUpdatePairU128` | 0 | 48 |
| All kernels | 1,030 | 1,078 |

## Doctests: head against main

Release doctest builds of this head (`33959e5`) and of main (`9c96c10`), run back to back in one
lab scheduler job:

| Suite | Head: cases passed | Main: cases passed |
|---|---|---|
| `omarchy_fused_chain_tests` | 97 of 105 | 95 of 104 |
| `omarchy_sdpa_split_tests` | 34 of 35 | 34 of 35 |
| `omarchy_capability_sim_tests`, 16 profiles of 23 cases | 362 of 368 | 360 of 368 |
| `omarchy_runtime_tests`, Vulkan device reopen | 1 of 1 | not run |

The new case `inkling qkvr norm stores the k/v rows into the cache windows` passes all 614,952 of
its assertions. For the plain norm, the K/V-conv norm and the `transpose_qkv` layout, it compares
`MLX_OMARCHY_KV_DIRECT=1` with `0` bit for bit (q, r, k, v and both caches): in place over three
decode steps whose second and third replay the cached fold plan, on a copy while the caller still
holds the caches (which keep their rows), and with a cache grown in the same eval. Each in-place
step keeps both cache buffers and runs one dispatch fewer; the copy case also runs one fewer; the
grown cache keeps the paste.

Every case that fails at head also fails on main:

- `fused_chain`: the 8 cases that fail at head fail on main, which fails one more (`sdpa online
  rope g13c blocked softmax`). `sdpa online rope batch2` fails a different number of assertions
  from run to run (2 at head, 1 on main here).
- `sdpa_split`: `inkling_relative_attention prefill matches the composed float32 reference`, 6
  failed assertions at both.
- `capability_sim`: `split-p2 dynamic fold matches the composed route per profile` fails under
  three profiles at head and five on main, a different set each run. `bf16 q4 g64 prefill routes
  per the profile` (`nvidia-c16-coopmat`) and `apple norm width 2560/4096 selection and
  fused-vs-composed bits` (`no-16bit-storage`) fail at both.

## Run identity

- Host: 16-inch M1 Max MacBook Pro. Vulkan device `Apple M1 Max (G13C C0)`, Borealis driver
  (`Mesa 26.3.0-devel, Borealis, derived from Honeykrisp`), Vulkan 1.4.363.
- Kernel: `Linux 7.3.0-2-20261110.1-lab-ARCH #2 SMP PREEMPT_DYNAMIC Thu Nov 12 03:29:12 UTC 2026 aarch64`.
- Firmware: OS firmware 13.5, iBoot1 `mBoot-18000.161.10`, m1n1 `1.0.0b18-g3f0fcc9d`.
- Vulkan driver package: `vulkan-aurora 1:26.3.0_devel.20261207.236187.ea19aab59df4-3`.
- Wheel: built from this PR's head, `mlx-omarchy 0.32.4.dev202612081100+33959e5` (sha256
  `5e2545e59cbb86c1f74cd10e089cd5587128b3607d51d588937cb56220cbc5fd`). Before any number the harness
  printed `verified=match` from `scripts/mlx_provenance.py` (`libmlx.so=sha256:0c21931668d90461`).
- mlx-lm 0.32.0 with this repository's series applied by `scripts/apply-mlx-lm-patches.sh`. Its
  other dependencies (transformers 5.16.1, huggingface_hub 1.33.0, numpy 2.5.4) come from the system
  MLX install's site-packages, which follow the venv's own on `sys.path`; `mlx` and `mlx_lm` load
  from the venv.
- Model: `mlx-community/Inkling-2-Mini-4bit` snapshot `9c0e2960609ba7cb40daf92c6f7bf8ed56e1dd62`,
  `config.json` sha256 `df541505558c5dcc6b1268129b015a016850a42cda7bfb8739ec58420df9238f`.
- Each run held the GPU as one lab scheduler job and started only once the 1-minute load average
  was below 1.5.

## Commands

On the 16-inch M1 Max, with `VK_ICD_FILENAMES` set to the Borealis ICD and `HF_HUB_OFFLINE=1`, from
`receipts/2026-12-08-inkling-rel-view/` (the harness merged with #1933, unchanged):

```
# A/B in one process: arm A writes the rows direct, arm B sets MLX_OMARCHY_KV_DIRECT=0
python3 -u decode_steady.py --rounds 6 --tokens 64 --warm 8 --trace \
  --ab MLX_OMARCHY_KV_DIRECT=0 --provenance ../../scripts/mlx_provenance.py
```

The doctests ran from Release builds (`-DMLX_BUILD_OMARCHY=ON -DMLX_BUILD_TESTS=ON
-DBUILD_SHARED_LIBS=OFF`) of this head and of main `9c96c10e824`: `omarchy_fused_chain_tests` (at
head also `'-tc=inkling qkvr norm stores*'` alone), `omarchy_sdpa_split_tests`, and
`omarchy_capability_sim_tests` under each of 16 profiles (`MLX_OMARCHY_ALLOW_NON_APPLE=1`), plus
`omarchy_runtime_tests -tc='*reopen*'` at head.
