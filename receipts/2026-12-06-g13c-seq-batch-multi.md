# Seq-batch QMM group on the Batch8R2S8 multi kernel — correct, ~1.5% slower

Date: 2026-12-06 (UTC). Lane w85. Branch `w85/qmm-seq-batch-multi`.

Sibling bf16 decode QMMs sharing a `[B, 1, K]` seq-batch x (B 5..8)
collapse into one `QmmVecQ4Batch8R2S8MultiBF16` dispatch: the multi
member partition over the Batch8R2S8 scalarized batch inner loop. -108
dispatches/step at batch-8 (36 layers x {q,k,v} 3->1 + {gate,up} 2->1).
Default on; killswitch `MLX_OMARCHY_QMM_VEC_BATCH_GROUP=0`. Epilogue,
window, dual-output, out-gate, res-norm and swiglu members refuse at
dispatch and replay per-node.

## Bug found and fixed during verification

k-sweep probe showed rows 1..7 all-zero outputs at every `k % 512 == 0`
(k 512..2560; k 896/448/2304 bit-exact). Root cause: the `k % 512 == 0`
single-row multi-variant gate (R2S16 trims; `qmm_g14c_multi_r2s16_
default_part` is true on G13C) fired `multi_r2s16_trim3_active` for
seq-batch groups and routed them to `QmmVecQ4MultiSubgroupBF16R2S16W2
UpfrontFast3M`, a single-row kernel that wrote only each member's first
N outputs. Fix: `!seq_batch` on the variant gate and on the
`group_columns` multi arm (primitives.cpp). Regression coverage:
doctest cell `{2560, 512}` added to the seq-batch case.

## Correctness

- doctest `*seq-batch*`: 2 cases, 50018 assertions, all pass; cells
  (k, n_qkv) = (896,512), (448,130), (2560,512) x batch 5/6/8,
  bit-exact vs per-node Batch8R2S8.
- k-sweep probe (2-member, batch 8, fixed seed): zero output diffs at
  k = 512, 1024, 1536, 2048, 2304, 2560.
- In-model: ids_sha `6533caebefc4db22` identical across 8/8 ABBA arms
  and the killswitch arm; `[swiglu-attach]` shows 3-member {q,k,v} and
  2-member {gate,up} groups forming per layer.

## Performance — negative

The +8.7% tok/s measured on the pre-fix build was an artifact of the
trim hijack (the hijacked kernel computed 1/8 of the x rows). With the
correct kernel:

- decode-isolated pairs (median decode_t over 3 reps x 3 pairs,
  batch-8, 48 tok, greedy, quiet host): A(off) 2.303/2.306/2.303s,
  B(on) 2.339/2.340/2.338s — ~1.5% slower, uniform direction.
- wall-clock A/B pairs x6 rounds (whole generate): medians A 118.6 vs
  B 118.9 tok/s — parity inside noise.
- op-level micro (qkv+gu cells, 200 iters): parity inside +-8% noise.

The dispatch savings do not pay against the multi-member kernel cost
on G13C; GPU-side timestamp profiling is unavailable on this board
(submission_timestamps refused).

Tune attempt — falsified: `QmmVecQ4Batch8R2S8Multi2WBF16` compiles the
merged kernel under `QMM_BATCH_2W_ONLY`, folding the runtime `%64`
branch to the single 2W loop (spv 172K vs merged 247K — single-body
codegen confirmed) and `seq_fast_2w` picks it at k%512 all-n8 shapes.
Still slower: A 2.384s vs B 2.453s median, 3/3 pairs, ids_sha
identical. The gap is not dual-body register pressure; the remaining
difference is structural (per-member `which` bodies and member-indexed
bindings vs the per-node single-binding loop).

## Environment

- source: `w85/qmm-seq-batch-multi` head `13d83f341`; measured wheel
  `0.32.4.dev202612061347+4c53ea17d` (worktree HEAD 4c53ea17d plus the
  same overlay diff; the post-measure strip removed the unrelated
  opt-in `QmmVecQ4MultiToken8SubgroupBF16S8` experiment, never
  dispatched in any arm)
- device: Apple M1 Max (G13C), Borealis/asahi ICD
- model: `mlx-community/Qwen3-4B-Instruct-2507-4bit`; mlx-lm pinned
  fork `94cdcae`
- commands: `/tmp/w85_seq_sweep.sh`, `/tmp/w85_seqbench.py`,
  `/tmp/w85_seq_decode.py`, `/tmp/w85_seq_pairs.sh` (bench venv
  `~/venvs/w85-bench`)

## Outcome

Bit-exact but ~1.5% slower decode — reported to Main for
revert/opt-in/tune decision (standing rule: no slower dead-by-default
routes). Main's call (2026-12-06): REVERT — never ship slower opt-in
code. The route lives on branch `w85/qmm-seq-batch-multi` (commits
`13d83f341` route + fix, `ff350ecc4` falsified 2W twin) as the durable
record alongside this receipt.
