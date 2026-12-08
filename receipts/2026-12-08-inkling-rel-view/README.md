# Inkling-2-Mini steady decode on the 16-inch M1 Max: one dependent dispatch per visit removed

The relative-logits mask branch of the inkling2 attention read `relative_states[0]`.
MLX lowers a single integer index to `take`, so every attention visit ran a one-row
gather (`TakeRowVec4`) between the Q/K/V/R norm and the mask kernel, and it had to
wait for the norm. In that branch `B == 1`, so `relative_states.squeeze(0)` is a view
of the same bytes and costs no dispatch. Both mlx-lm series carry the change, in
`mlx-lm-inkling2-loop.patch` and in `mlx-lm-inkling2-q8kv-multitoken.patch`.

## Result

Greedy decode, 64 tokens per prompt after an evaluated prefill; the first 8 token
intervals are dropped. Process-level ABBA: arm A imports the installed mlx-lm, arm B a
copy that differs only in that line. Each process runs one warmup round and 3 scored
rounds; a cell averages the medians of the arm's two processes.

| Prompt | A ms/token | B ms/token | B/A |
|---|---|---|---|
| chat | 23.108 | 22.752 | 0.985 |
| code | 23.118 | 22.765 | 0.985 |
| eng | 23.149 | 22.804 | 0.985 |

- Dispatches per decode token: 1210 (A), 1162 (B). The only kernel whose count
  changes is `TakeRowVec4`: 48 per token in A, 0 in B.
- Tokens: every round of both arms produces the same tokens (digests
  `88f1da571a296ebc` chat, `0e200c619aa46e3f` code, `562158fd0c94d9c1` eng).
- Per removed dispatch: about 7.3 us.

## What one dispatch costs

`dispatch_cost.py`, same wheel, no GPU profiler: 1000 bf16 element-wise adds per
sample. In "chain" each add reads the previous result; in "fan" the adds are
independent. Median of 15 samples:

| Elements | Dependent us per dispatch | Independent us per dispatch |
|---|---|---|
| 1024 | 6.46 | 1.87 |
| 8192 | 8.34 | 2.06 |
| 65536 | 7.37 | 3.76 |

A decode token makes 48 layer visits. In a GPU profile of this decode, a prelude or
coda visit runs 17 dispatches, 14 of them after a barrier; a core visit that reads
messages runs 27, 20 after a barrier. Merging two independent neighbours saves about
2 us; removing a step from the dependent chain saves about 6.5-8 us.

## Steady decode census (arm A)

`decode_steady.py --trace` counts the dispatches of 16 synchronous decode tokens.
Per token, 1210 in total:

| Per token | Kernel |
|---|---|
| 96 | `InklingRmsNormCastVec4Sg32BF16` |
| 88 | `GatherQmmNvfp4L8S8BF16` |
| 84 | `QmmVecQ4MultiSubgroupBF16R2S8W2` |
| 80 | `InklingShortConvBF16` |
| 72 | `DepthAttentionVec4Sg32F32`, `InklingMessageGatePreDownR2Vec4Sg32BF16` |
| 56 | `InklingMessageGatePostR64Vec2Sg32F32` |
| 48 | `InklingQkvrNormSg32BF16`, `TakeRowVec4`, `SliceUpdatePairU128`, `InklingRelLogitsMask2DBF16`, `QmmVecQ4WordSubgroupBF16R2S8W2Fast`, `InklingPostAttnConvNormSplitApplySg32BF16`, `DepthAttentionNormVec4Sg32BF16`, `InklingMoeRouterFusedVec4Sg32F32`, `InklingMoeCombineBF16`, `InklingPostMlpConvResSplitApplySg32BF16` |
| 41 | `QmmVecQ4WordSubgroupBF16R2S8W2` |
| 32 | `SdpaDecodeSingleMsOutgateBF16Hd128` |
| 16 | `InklingDynShortConvBF16`, `InklingMessageGatePreDownX3Sg32BF16`, `InklingMessageGatePostX3Sg32F32`, `SdpaDecodeSingleMsBF16Hd128`, `InklingGatedMulBF16` |
| 8 | `GatherQmmMxfp8W4R4S8BF16` |
| 1-7 | `CastBF16F32` (7), `FastRmsNormF32Vec4` (6), `FastRmsNormBF16` (2), `BinarySimpleF32` (2), `GatherDequantBF16`, `ElementwiseF32`, `ArgReduceChunkF32`, `ArgReduceCombine` |

The installed wheel predates the combined expert kernel on main, which folds
`InklingMoeCombineBF16` into the second expert GEMM.

## Run identity

- Host: 16-inch M1 Max MacBook Pro (`apple,j316c`, `apple,t6001`). Vulkan device
  `Apple M1 Max (G13C C0)`, Borealis driver, Vulkan 1.4.363.
- Kernel: `Linux 7.3.0-2-20261110.1-lab-ARCH #2 SMP PREEMPT_DYNAMIC Thu Nov 12 03:29:12 UTC 2026 aarch64`.
- Firmware: OS firmware 13.5, `iBoot-8422.141.2`, m1n1 `1.0.0b18-g3f0fcc9d`.
- Vulkan driver: `vulkan-aurora 1:26.3.0_devel.20261207.236187.ea19aab59df4-3`.
- Wheel: the installed `0.32.4.dev202612052121+6d50a472c`; `scripts/mlx_provenance.py`
  reports `verified=match` (`libmlx.so` sha256 `0ac9b8e9fd56cc40599fe4191be55ab72fe8bc8bebfaa2122e356c673b43bf16`).
- mlx-lm: the installed tree for arm A; arm B is a copy with the one changed line
  (the run log prints the diff and both file hashes).
- Model: `mlx-community/Inkling-2-Mini-4bit` snapshot
  `9c0e2960609ba7cb40daf92c6f7bf8ed56e1dd62`, `config.json` sha256
  `df541505558c5dcc6b1268129b015a016850a42cda7bfb8739ec58420df9238f`.
- Every run held the GPU as one lab scheduler job, with no other GPU use and no GPU
  timeouts recorded. The A/B job opened the device in six fresh processes (four timed,
  two traced); all exited 0.

## Commands

From this directory on the 16-inch M1 Max, with `VK_ICD_FILENAMES` set to the
Borealis ICD and `HF_HUB_OFFLINE=1`:

```
# Baseline and census
python3 -u decode_steady.py --rounds 4 --tokens 64 --warm 8 --trace
# Dispatch cost
python3 -u dispatch_cost.py
# ABBA, run in this order; arm B puts the edited mlx-lm copy first on PYTHONPATH
python3 -u decode_steady.py --rounds 3 --tokens 64 --warm 8 --trace                     # A
PYTHONPATH=<edited mlx-lm> python3 -u decode_steady.py --rounds 3 --tokens 64 --warm 8 --trace  # B
PYTHONPATH=<edited mlx-lm> python3 -u decode_steady.py --rounds 3 --tokens 64 --warm 8          # B
python3 -u decode_steady.py --rounds 3 --tokens 64 --warm 8                             # A
```

After these runs, both scripts gained fail-closed trace checks: they exit when a trace
child fails, when its markers are missing or out of order, or when the window holds no
dispatch. In the runs above the decode trace children exited 0 (the logs print `rc=0`
with 1210 and 1162 dispatches per token), and every probe window held exactly 1000
dispatches.

Both scripts now also refuse to measure unless `scripts/mlx_provenance.py` reports
`verified=match` for the binaries they load. They print its provenance line before the
first measurement and exit 3 on any other result. A copy that runs outside this checkout
passes `--provenance PATH`. In the runs above, the baseline ran this check and printed
`verified=match`; the dispatch-cost and ABBA runs used the same installed wheel without it.
