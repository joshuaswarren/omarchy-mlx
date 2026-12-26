# FloMoT-style single-token internal repair on Inkling-2 DFlash2

Source: [FloMoT, arXiv:2612.40371v1, §6.1 and Appendix C.5](https://arxiv.org/html/2612.40371v1#A3.SS5).

## Exact transfer, not nucleus membership

FloMoT retains the original draft suffix after replacing the first interior rejection. Its reported top-p membership rule does **not** preserve the target distribution (Appendix C.5), so this ablation transfers only the suffix replay. The DFlash2 verifier still obtains each output token from its existing target sampler. A draft token is credited as accepted only if it matches that output. On the first mismatch, the target-sampled token is the replacement. We rewind the rejected KV and convolution rows, pass the replacement as the new anchor, and verify the original suffix at most once. No second drafter call or repair-specific RNG draw is used. First/last-position mismatches and full acceptance do not trigger repair. DFlash2's existing target bonus/fallback policy is unchanged in both arms.

For a fixed correctly conditioned target distribution, emitting the target draw whether it equals the proposed token or not preserves the output conditional exactly. The same rule applies after repair, now conditioned on the repaired prefix. This is a statement about the verification policy; numerical parity of a model's differently shaped target kernels must still be qualified on that model/backend.

The ablation is off by default (`internal_repair=True` or `MLX_OMARCHY_DFLASH2_INTERNAL_REPAIR=1` opts in). A copied proposal and the expert-I/O path retain their ordinary verification behavior. Both mlx-lm patch series carry the same implementation.

## Parity tested

On MLX CPU, both arms matched an independent serial target for greedy and seeded top-p sampling, including bit-identical reported logprobs. The fixture makes logits depend on the live prefix and checks the actual MTP KV/convolution rollback helpers, accepted-draft flags, retained tap order, first/last/middle rejections, full acceptance, a second mismatch, and stopping on the replacement before another target pass. Thirteen focused DFlash2 contract tests passed, plus the adjacent tree patch installation check.

## Matched ABBA

The exact production verifier ran with repair off (A) and on (B) in the same committed checkout `607c73fdc792ad6db2bdb01a6d3184114e6c85b0`; patched module SHA-256 `0757cd6002e4624b6e156c9cab463d309b9ac0cead724b5fd0324c7a4cddd46a`. Runtime: published MLX 0.32.4 CPU wheel, loaded binaries matched their RECORDs. Hardware: one pinned AMD EPYC 7443P 24-Core Processor logical CPU, `OMP_NUM_THREADS=1`. `16m1mbp` had active render clients and `jwm2` did not resolve during the availability check; no GPU or real-checkpoint results are claimed.

The benchmark uses the production generator with a weight-free causal target (real MLX projections) and a scripted drafter. All legs use the same 96 output tokens, up to seven proposals per block and fixed seed, with warmups before seven matched ABBA cycles. In the recoverable workloads, an injected interior mismatch leaves an intentionally correct tail; the dead-suffix control also injects a mismatch at the next token. Both arms reproduced the independent serial target's tokens and logprob bits on every leg.

| Controlled workload | Mean accepted originals, off → on | Repair attempts / hits (on) | Median tok/s, off → on | Median ms/proposal, off → on | Paired throughput |
|---|---:|---:|---:|---:|---:|
| greedy-recoverable | 1.00 → 6.00 | 12 / 12 (100%) | 3,198.1 → 4,928.3 | 0.626 → 1.624 | 1.64× |
| greedy-dead-suffix | 1.00 → 1.00 | 31 / 0 (0%) | 1,904.9 → 1,772.4 | 1.050 → 1.693 | 0.90× |
| top-p-recoverable | 1.00 → 6.00 | 12 / 12 (100%) | 533.1 → 654.7 | 3.752 → 12.223 | 1.39× |

Acceptance counts only original drafts (including rescued suffix tokens), not the sampled repair or bonus. Hit rate is the share of attempted repairs accepting at least one suffix token; with repair off there are no attempts. Proposal latency includes all verifier passes and output materialization, so a repair can increase latency per proposal but still increase throughput by committing more tokens. Paired throughput is the median ratio of total A to B wall time within each cycle. The dead-suffix control shows that replay can be a net cost when it does not recover useful tokens. Neither fixture's repair rate estimates the rate on real prompts.

Raw ABBA legs, binary hashes and counters: [2026-12-26-flomot-single-token-repair-dflash-abba.json](2026-12-26-flomot-single-token-repair-dflash-abba.json).

```sh
OMP_NUM_THREADS=1 taskset -c <available-cpu> python -m scripts.bench_flomot_repair_abba \
  --cycles 7 --tokens 96 --out repair-abba.json
```
