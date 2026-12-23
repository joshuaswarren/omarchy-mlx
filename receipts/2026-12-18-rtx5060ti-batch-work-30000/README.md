# RTX 5060 Ti decode: dense batch-work budget 15000 to 30000, +1.8% to +15.7% on four models, logprobs identical

Date: 2026-12-18. Device: NVIDIA GeForce RTX 5060 Ti 16 GB (ADTLINK UT4G eGPU over Thunderbolt), Vulkan driver 620.73.04, no display attached, Linux `7.3.0-6-2-egpu-ARCH`. One wheel for every leg (`0.32.4.dev202612160710+diag.4914025`, built from main before this change), one boot, one card, legs run one at a time under an exclusive lock.

## Result

The dense-decode field of the RTX 5060 Ti row in `kBatchWorkCalibration` (`encoder.h`) goes from 15000 to 30000. The prefill (10000), nvfp4 MoE (80000) and affine-Q4 MoE (20000) fields and every other board's row are unchanged.

Confirmatory A/B, shipped row (A) against `MLX_OMARCHY_BATCH_WORK=30000` (B), 128 greedy tokens. Per cell: one discarded warm leg, then 12 interleaved legs in the order A B B A B A A B A B B A. Medians of 6 legs each; "pairs" counts the six adjacent A/B pairs in which B is above A.

| Model (4-bit) | ctx512 B/A | pairs | ctx2048 B/A | pairs |
|---|---|---|---|---|
| Qwen3-4B | +5.24% | 6/6 | +4.65% | 5/6 |
| Qwen3.8-9B | +8.50% | 6/6 | +6.48% | 6/6 |
| Qwen3.5-2B | +6.98% | 6/6 | +15.72% | 6/6 |
| Qwen3.5-0.8B | +12.64% | 6/6 | +1.77% | 4/6 |

Two cells are not clean. Qwen3-4B at ctx2048 has one outlier pair (B/A 0.8895: a 100.7 tok/s B leg against a 113.2 tok/s A leg; the other five pairs are 1.042 to 1.050; the two depressed legs are the last two of the cell, which points at an ambient disturbance and not at the arm). Qwen3.5-0.8B at ctx2048 is +1.77% with overlapping legs and a pair range of 0.958 to 1.117, which is not separated from noise. In four cells (4B ctx512, 2B ctx512, 2B ctx2048, 0.8B ctx512) every B leg is above every A leg; in the other four the legs overlap. The full tables are in `data/tables.txt` and the legs in `data/abba-confirm.tsv`.

## Numerics

Scheduling only. The budget decides where a decode token is cut into queue submissions; every submission waits on the previous completion value and dependency barriers are kept inside a submission (`encoder.h`, `proofs/Replay.lean`), so no kernel, input or order changes. Measured: the full float32 logprob vector, hashed at every step, is identical at all 128 decode steps for A and B in all 8 cells (`data/tables.txt`, parity block). Every leg within a cell reports the same greedy ids hash (104 legs). The ids hash is the weaker evidence: the pinned prompt is one sentence repeated, so the 9B and the 0.8B, which both copy it, produce the same ids (6 distinct hashes across the 8 cells), while their per-step logprob hashes share none of the 128 steps. The logprob comparison is the numerics evidence.

## Why 30000, and why not a bigger number

Considering the 4B alone, a higher dose looked better. Three passes of rotated doses on four models say otherwise (`data/dose-pass*.tsv`, tables in `data/tables.txt`; medians of 3 rotated rounds, change against the shipped row, blank = not measured). The 4B was measured in two passes at 20000 and 30000 (pass 1 / pass 2), and the two passes differ by 2.3 points at 30000, which is the run-to-run noise to keep in mind when reading the rest:

| Dose | Qwen3-4B | Qwen3.8-9B | Qwen3.5-2B | Qwen3.5-0.8B |
|---|---|---|---|---|
| 20000 | +3.7% / +3.9% | -0.4% | -6.6% | +7.6% |
| 25000 | +0.5% | | | +18.9% |
| 30000 | +5.4% / +3.1% | +3.5% | +2.7% | +17.6% |
| 35000 | +8.7% | +2.9% | +4.7% | -11.0% |
| 40000 | +7.5% | +2.9% | -8.8% | -11.0% |
| 50000 | +3.0% | +3.0% | -8.2% | |

The curve is not monotonic and has a cliff at the size where one token's work-groups fit in one submission, which depends on the model. 35000 is the best dose on the 4B and loses 11% on the 0.8B. 30000 is the only dose in the table that is positive on all four models. In the confirmatory run it is positive in all eight cells.

Mechanism, from the production predicate (`scripts/batch_work_row_check.cpp` in this directory, run against the real header): one Qwen3-4B decode token is 224 dispatches and 53083 work-groups, identical at ctx512 and ctx2048. `batch_over_budget` cuts it into 6, 4, 3, 2, 2, 2 and 1 submissions at 10000, 15000, 20000, 30000, 35000, 40000 and 60000. The 4 at 15000 matches the 4.0 `vkQueueSubmit` per token in the profile trace. Submission count alone does not explain the curve: 30000 and 35000 both give 2 and differ by 5.6 percentage points on the 4B, so where the cut falls inside the token matters too.

## Where this came from

Coreglass profile of Qwen3-4B decode on the card (`data/decode-census-*.txt`, `data/gap-census-ctx512.txt`):

- 224 dispatches and 6.516 ms of summed kernel time per token (ctx512). The shipped-row arm of the A/B decodes at 130.5 tok/s, 7.66 ms per token, so about 1.1 ms per token sits outside kernels.
- Inside a submission the kernels run back to back: median gap 0.35 us, 179 us per token in total. There is no barrier bubble to remove.
- The three QKV tile variants measured in the earlier R2S16 receipt take 55.6, 54.3 and 54.7 us per call (`data/qkv-tile-arms-census.txt`), so the QKV tile is not the lever.
- This card was already documented as host-bound over Thunderbolt (`encoder.h`, and the 2026-12-12 dispatch-fusion screen receipt), with fusion and split-K screens negative. What remained was the cut position, which is a table value.

During the confirmatory run `nvidia-smi` at 1 Hz shows non-zero utilisation in 1597 of 1810 samples, a 100% peak, an SM clock up to 2977 MHz and up to 133 W (`data/smi-summary-confirm.txt`).

## Limits

- Env dose on one wheel, not a rebuilt row. A is the wheel's own shipped row; in pass 1 the explicit `MLX_OMARCHY_BATCH_WORK=15000` arm matched it (-0.02%), which confirms the wheel carries 15000. The env variable overrides all four budget classes at once, the row changes only the dense field; these legs time decode only, and prefill keeps its own 10000 field. `scripts/batch_work_row_check.cpp` checks the row itself against the production header.
- The previous value was not unmeasured. The row comment recorded a 6-pair env A/B of 15000 against 20000 (+~2%) with no receipt file. It compared only those two doses, and nothing above 20000 had been swept on a 4B or 9B model.
- Models measured: 0.8B, 2B, 4B and 9B, ctx512 and ctx2048, 128 tokens. Not measured: models smaller than 0.8B, dense models above 9B, other contexts. The 0.8B's cliff is between 30000 and 35000, so a model with fewer work-groups per token than the 0.8B can reach its cliff below 30000 and could lose against the old value. An adaptive budget (cut at a fraction of the previous token's work) would remove that dependence; it is not done here.
- The workload is one pinned prompt, a repeated sentence, 128 tokens. Dispatch shapes and work-group counts do not depend on token content, so the submission cuts do not either, but throughput on natural text was not measured.
- Pass 1's 9B legs all failed on a missing chat template; pass 2 reran them with `--raw-prompt`. Pass 1 therefore has Qwen3-4B only.
- One leg (pass 3, 40000) exited with `corrupted double-linked list` (exit 134) after printing its complete result. The earlier receipt for this wheel also saw exits by signal after a complete result. The cause is not investigated and is not attributed to the dose; every leg in the data printed a result.
- No SASS or PTX analysis: the card runs through the Vulkan driver and the host has no CUDA toolchain. A host-side `perf` profile was refused by the kernel for an unprivileged user and no sysctl was changed.
- Some lines of the lab's wrapper receipt were clipped by interleaved guard output, so the tables are built from each leg's own log, not from the wrapper receipt.

## Reproduce

`scripts/dose-sweep-pass{1,2}.sh`, `scripts/dose-sweep-pass3-small-model.sh` and `scripts/abba-confirm.sh` take `WORKDIR`, `REPO`, `MODELS` and `PROMPTS` from the environment. `scripts/dose_table.py DIR` and `scripts/abba_table.py DIR` rebuild the tables from the per-leg logs; `scripts/decode_census.py`, `scripts/gap_census.py` and `scripts/token_groups.py` read a `MLX_OMARCHY_GPU_PROFILE` trace and its markers. The row checks are `tests/test_rtx5060ti_batch_work_row.py` (runs in CI) and `scripts/batch_work_row_check.cpp` (`g++ -std=c++20`, headers only).
