# The un-tiled fallback matmuls are not prefill work: DeepSeek-V2-Lite decode +55.6% / +30.1% on the RTX 5060 Ti, logprobs identical

`is_prefill_work_kernel_name` (encoder.h) decides which batch work budget a submission takes on a board whose prefill budget
differs from its dense one. It counted every `Matmul*` kernel except `MatmulVec*` as prefill work. Three of those kernels,
`MatmulF32`, `MatmulF16` and `MatmulBF16`, are the un-tiled small-shape fallback and also run inside 1-token decode: MLA attention
(DeepSeek-V2) dispatches `MatmulF16` 54 times per decode token. Every decode submission of such a model therefore carried a
"prefill" kernel and took `prefill_budget` instead of the dense budget. On the RTX 5060 Ti (#2602: prefill budget 3000, dense
30000) that cut a decode token into many short submissions.

The fix names the three fallbacks once (`is_scalar_matmul_fallback_kernel_name`) and leaves them out of the prefill class. Tiled,
direct and Coopmat matmuls, the `Qmm`/`QmmPrefill`/`GatherQmmTile`/`SdpaCausalFlash`/`GatedDeltaPrefill` families are unchanged.
Scheduling only: a submission waits on the previous one, so the cut points move and no kernel computes anything different.

## Evidence for the mechanism (`data/profile-deepseek-decode-classes.txt`)

Dispatch trace of DeepSeek-Coder-V2-Lite-Instruct 4-bit decode (`MLX_OMARCHY_GPU_PROFILE`, `scripts/profile-moe-decode.sh`,
`scripts/decode_classes.py`; the trace was taken on an Intel Arc Pro B60, the kernel names are the same on every board):
916 dispatches and 109,270 work-groups per token, **54 prefill-class dispatches per token, all `MatmulF16`**, and every one of the
31 submissions in the window holds one. At a budget at or above the token's work-groups the token is one submission; at 3000 or
30000 it is many.

## Result (RTX 5060 Ti, two release wheels from the same commit, no env override)

BB is main as it stands, BF is main plus this rule. Matched, interleaved legs: one discarded warm leg per cell, then 4 rotated
rounds, 64 greedy tokens, `prefill_tps` and `decode_tps` from the same legs (`scripts/rowbuilt-compare-5060.sh`,
`scripts/rowbuilt_table.py`, `data/tables-rowbuilt-4-rounds.txt`, per-leg rows in `data/rowbuilt-5060-main-vs-rule-4-rounds.tsv`).
The median of the paired per-round ratio BF/BB:

| Model (4-bit) | ctx512 decode | ctx2048 decode | ctx512 prefill | ctx2048 prefill |
|---|---|---|---|---|
| DeepSeek-Coder-V2-Lite | **+55.62%** (4/4) | **+30.12%** (4/4) | -1.33% (2/4) | -1.18% (1/4) |
| Qwen3-4B | +0.03% | +0.63% | +2.80% (4/4) | +3.67% (4/4) |
| Qwen3.5-0.8B | -0.16% | +0.45% | -1.59% | +6.60% (4/4) |
| Qwen3.5-2B | +0.07% | -2.68% (0/4) | +0.46% | -0.41% |
| Qwen3.8-9B | -0.12% | +0.08% | -0.52% | -8.06% (two outlier legs) |

DeepSeek decode goes from 73.96 to 114.09 tok/s at ctx512 and from 58.71 to 76.42 tok/s at ctx2048 (medians). The ratios are
1.549 1.563 1.496 1.576 and 1.303 1.310 1.294 1.299, so every round agrees.

The 2B decode cell (-2.68%, 0/4) and the 9B ctx2048 prefill cell (-8.06%, ratios 0.838 0.829 1.015 1.000) were not explained by
the first run, so the two models were run again with 6 rounds (`data/tables-dense-rerun-6-rounds.txt`): 9B prefill -0.75% /
-0.44%, decode +0.32% / -0.05%; 2B prefill -0.66% / -0.19%, decode -1.11% / -0.29%. Both anomalies are inside the noise of the
host; no dense model moves by more than about 1% in the rerun. The 4B prefill gain (+2.8%, +3.7%, all rounds up) and the 0.8B
ctx2048 prefill gain (+6.6%) are real in this run, and I have no mechanism for them; they are not claimed.

## Numerics

Per-step full float32 logprob vectors, 128 greedy steps, main against the rule, ctx512 and ctx2048, five models: **128 of 128
steps identical in all 10 cells** (`scripts/rowbuilt-parity-5060.sh`, `scripts/parity_table.py`, `data/parity-5060.txt`).
The prefill result feeds every decode step through the caches, so identical decode logprobs cover prefill as well.

## Tests

- `tests/test_scalar_matmul_not_prefill_work.py`: pins the three names, that the classifier uses the helper, that every prefill
  family is still listed, and the runtime assertions. 3 of 5 fail on main, 5 of 5 pass here, 8 of 8 mutants killed.
- `overlay/tests/omarchy/test_runtime.cpp`: `is_prefill_work_kernel_name` is false for the three fallbacks and true for tiled
  Xe16 and Nax matmuls.
- `scripts/scalar_matmul_class_check.cpp` runs the production `encoder.h` functions: 5 checks fail against main's header, 0
  against this one, including a DeepSeek-style decode batch budgeting as dense (30000) and a batch with a prefill qmm tile as
  prefill (3000) on the 5060 row.
- `proofs/verify_pin.py`: only the `encoder.h` digest is re-stamped; the Lean models cover barriers, dispatch and replay at
  arbitrary submission boundaries and this diff moves where a budget cuts a submission. 13 pins match.
  `fused_parity_gate.py check` passes.
- The 102 test files that read the backend show the same 13 failing ids on main and with this change (they fail on a complete
  export without git or a GPU); none are new.

## Limits

- Measured on the RTX 5060 Ti only. The rule applies to every board with a prefill budget different from its dense budget (G13C,
  G13G, G14C, G17C, GFX1201, RTX 5060 Ti): on those boards an MLA decode token should stop taking the prefill budget, and a
  prefill batch made only of the three fallbacks (tiny prompts) now takes the dense budget. Neither is measured there.
- The measured wheel also carries a table row for another board that this rule does not read; the 5060 numbers do not depend on it.
- DeepSeek-Coder-V2-Lite is the only MLA/MoE model measured. Its prefill moves -1.3% / -1.2% with 2 of 4 and 1 of 4 rounds up,
  which I read as noise, not as a gain or a cost.
- 64 decode tokens per leg; no longer decode was run.
- The first comparison run overlapped another run on the same host for part of its legs and was discarded. The numbers above come
  from runs where every leg took one shared lock with my other runs; rows from other users of the same host were not excluded.
