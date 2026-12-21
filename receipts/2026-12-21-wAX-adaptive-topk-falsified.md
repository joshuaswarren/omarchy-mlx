# 2026-12-21 — Routing-entropy adaptive top-k {4,6,8}: measured and falsified (wAX)

Receipts-only. Nothing here changes shipped code. The experiment branch is
`wAX/qwen4-exp-adaptive-topk` at `74207119af8` (env-gated, default off); this
receipt records why it does not ship as a Python-level lever.

## Hypothesis

For the vendored `qwen4_exp` `SparseMoeBlock` (E=256 experts, trained top-8,
HID=2048, MoE HID=512), tokens whose router distribution is confident
(low Shannon entropy over the full softmax) could run top-4 or top-6 instead
of top-8, cutting expert-gather work on decode and prefill alike.

## Implementation measured

`MLX_OMARCHY_MOE_ADAPTIVE_TOPK=1` with `*_T4`/`*_T6` entropy cutoffs in nats.
Per call: softmax router probs → entropy → `k_row` per row → `.tolist()`
(D2H sync) → rows permuted into contiguous k=4/6/8 tiers → up to three
`switch_mlp` calls + take/scatter inverse → shared expert unchanged. With
every row at k=8 the output is bit-identical to stock (contract-tested).
`tests/test_qwen4_exp_adaptive_topk.py`: 9/9 pass on the GPU venv, including
the all-k8 parity case and the moe-combine patcher anchor.

## Host and method

macstudio, Apple M1 Ultra, Metal 4. venv14: `mlx-lm 0.32.2` + the vendored
`qwen4_exp` from the experiment branch. `SparseMoeBlock` called directly,
median of 20–50 timed iters per arm, arms measured interleaved in one
process; stock arm re-measured per row count with the gate off
(`MLX_OMARCHY_MOE_ADAPTIVE_TOPK=0`).

## Measured (ms per SparseMoeBlock call)

Decode/prefill sweep, stock vs adaptive forced all-k8 (pure overhead, zero
savings) vs adaptive forced all-k4 (maximum savings, still pays overhead):

| rows | stock | adaptive all-k8 | adaptive all-k4 |
|---|---|---|---|
| 1    | 0.995 | 2.017 (+102.6%) | 1.818 (+82.6%) |
| 8    | 2.239 | 3.289 (+46.9%)  | 2.511 (+12.1%) |
| 64   | 5.155 | 6.449 (+25.1%)  | 5.591 (+8.5%)  |
| 256  | 6.403 | 7.721 (+20.6%)  | 7.432 (+16.1%) |

Earlier same-day run (bench_adaptive.py, rows 1/8 only, different GPU
occupancy): stock 1.416 vs adaptive 1.712 (+20.9%) at rows=1; 2.297 vs
4.726 (+105.7%) at rows=8. Absolute overhead ~0.7–1.7 ms per call is stable
across runs; only the stock baseline moves with machine load.

Manual decomposition at rows=1 (bench_sync2.py): full stock block 0.945 ms;
top-k tail alone k=8 0.710 / k=6 0.686 / k=4 0.677 ms; `switch_mlp` alone
k=8 0.761 vs k=4 0.562 ms. The entire expert-count saving available is
~0.2 ms inside `switch_mlp` and ~0.03 ms in the combine tail — an order of
magnitude below the per-call overhead.

## Why it loses

1. **One D2H sync per block per call.** `k_row.tolist()` stalls the pipeline
   every MoE block — ~40 blocks per decode step — to read back a decision
   the GPU could make itself.
2. **Permutation scatter.** Up to three `switch_mlp` dispatches plus
   take/invert-take around them replace the stock single fused call; at
   decode rows the extra dispatch latency exceeds any expert-slot saving.
3. **The saving does not amortize.** Overhead is ~constant per call
   (+1.0 ms at rows=1 shrinking to +1.3 ms at rows=256 in absolute terms),
   while `switch_mlp` cost grows with rows — relative overhead falls but
   never crosses zero even when every row is forced to the cheapest k=4.

## Verdict

**Falsified as a Python-level lever at every measured shape** — decode
(rows 1, 8) and prefill/batch (rows 64, 256). A shipping version needs the
routing decision and the tiered expert dispatch fused into one on-device
path (Metal kernel or graph-level segmentation without host sync); the
Python orchestration layer measured here cannot pay for its own sync.

## Not measured

- Real router-entropy distributions on a live model (benches used uniform
  random logits; thresholds were forced, so tier mix is untested — but the
  overhead floor is independent of tier mix).
- A fused implementation (no sync, single dispatch); that is the only
  shape that could beat stock and is out of scope for this receipt.
