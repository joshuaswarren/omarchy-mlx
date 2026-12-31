# G24 full-stack ABBA, green measurement with a partial gate (CI 52928222476)

2026-12-31, lane cez/ba3441ad. Workflow: .github/workflows/full-stack-abba.yml
(run 52928222476, commit 412ee4c56), macos-15 runner, "Apple Paravirtual
device", mlx 0.32.4 + mlx-lm 0.31.3 wheels. Command:
`python -m scripts.full_stack_abba --out g24-full-stack.json`, schema
g24-full-stack-abba/4. The JSON in this directory is the unmodified upload.

## Verdicts

| family | speedup est [95% CI] | ppl ratio | quality p | passed |
|---|---|---|---|---|
| qwen3 | 2.034 [1.942, 2.135] | 1.000 | 0.0000 | False (low < 2) |
| llama | 1.686 [1.600, 1.781] | 1.008 | 0.0000 | False |
| gemma3_text | 1.205 [1.142, 1.275] | 1.016 | 0.0000 | False |

Quality parity (perplexity TOST within 1.05, p < 0.05) holds on all three
families for the first time - the head-dominated plan (unquantized tied
readout, 8-bit transformer for Gemma) and the causal-string SDPA path in
PrefixKV fixed Gemma's quality gate (CI 52817060986 measured 1.190 median
ppl ratio, TOST p = 1.0; this run 1.016, p < 0.0001).

## What the number means for G24

The goal's matched-decode-leg claim - >=2x effective tok/s vs BF16 with
bootstrap CI quality parity - is met as a point estimate on Qwen3
(2.034x, CI straddles 2.0) and missed on SmolLM2 (1.69x) and Gemma
(1.21x). The all-three gate records `passed: false`; every family is
measured and reported in every receipt.

## Recorded negative results that bound the remaining gap

- Markov suffix acceptance is front-loaded and capped: p1 ~0.17, later
  drafted tokens ~0.05, tokens/round 1.40-1.44 across all three families
  (local stream replay, 20 pinned questions, quantized-model greedy
  streams) - CI accepted/leg 17.7-19.4 on the 30-question set agrees.
- The distilled block drafter (in-CI training, one trunk layer) reached
  0.559 holdout head-1 agreement with per-position heads but its per-round
  propose cost exceeded the verify it saved (arm B fell to 0.81x, CI
  52909152227); reading every head at the anchor position made the propose
  cheap and collapsed the signal to 0.089/0.053 (CI 52920502685 partial).
  Closing SmolLM2 and Gemma needs conditioned sequential drafting with a
  cached trunk (EAGLE-style) plus the head-dominated cost structure
  changes; that is future work beyond this receipt.
