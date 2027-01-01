# G24 per-step acceptance and quantization divergence (PR #3282)

2027-01-01, lane cez/876cc457. `scripts/spec_acceptance_profile.py` profiles
the merged DFlash2 + layerwise mixed path (PR #3117) on one fixed 2048-token
prompt. Three arms in one process, one wheel:

| Arm | Weights | Decode |
|---|---|---|
| A | BF16 | plain greedy, the reference stream |
| S | the same BF16 weights | DFlash2 suffix drafting |
| Q | layerwise mixed oQ3e 4/8-bit + one STQ-4 `pair1-w16-v1` expert bank | DFlash2 suffix drafting |

S against A is the control that makes the attribution possible. Both arms run
byte-identical weights through different loops, so a differing token there is a
draft/verify defect. S is scored first and the run exits **5** when it differs:
arm Q is then never scored and no quantization verdict is written. Q against A
is the quantization number and exits 4 when it exceeds the ceiling.

Host and boot identifiers, local paths and process listings are redacted.
`SHA256SUMS` covers every file here; the numbers are unmodified.

## Provenance

- `mlx-cpu` 0.32.5 (`mlx 0.32.5 mx=0.32.5 verified=match`), x86_64 CPU oracle
  container, kernel `7.0.14-37-pve`. **Not** an Apple Silicon device number:
  every receipt records `valid_for_comparison: false`.
- `mlx-lm` 0.32.0 with this tree's `patches/` series applied by
  `scripts/apply-mlx-lm-patches.sh`.
- `MLX_TEST_UPSTREAM_CPU=1`, `MLX_OMARCHY_DFLASH2_KERNELS=0`. The STQ-4 bank
  ran on the documented CPU inverse shim (`install_stq_cpu_inverse`), which
  reconstructs the bank through `tests/stq4_fixture.unpack_reference`.
- Loaded binaries verified against the wheel RECORD before any number was
  emitted: `core.cpython-311-x86_64-linux-gnu.so=sha256:488b7b2df84f738d`,
  `libmlx.so=sha256:2ce0d7cd60baff1e`.
- Micro Inkling-2 target from `tests/test_mlx_lm_inkling2_load.micro_model_args`
  at hidden 128 (STQ packs 128-wide tiles), random init at seed 0, float32.
  The DFlash2 drafter is `load_dflash2` defaults (quant_bits 8, group 64).
- Harness commit per file, from the `provenance` line each run printed:
  - `profile-rule-1024.json` — `23c5cc695-dirty`
  - `profile-rule-2048.json` — `3450df84a-dirty`
  - `profile-random-1024.json` — `23c5cc695-dirty`
  - `profile-random-2048.json` — `0091330c2-dirty` (pre-dates the 1024 default
    and the S-first ordering; kept as the original measurement)
- Commands, all `--prompt-tokens 2048`:
  - `--steps 1024 --rule-target --out profile-rule-1024.json` (exit 0)
  - `--steps 1024 --out profile-random-1024.json` (exit 4, a recorded negative
    result)
  - `--steps 64 --rule-target --out profile-rule-2048.json` (exit 0)
  - `--steps 64 --out profile-random-2048.json` (exit 4, a recorded negative
    result)

## Resolution: why 1024 steps, not 64

The ceiling is a fraction of the emitted stream, so one token must be able to
fall below it. Over 64 tokens one differing token is 1.56%; over 1024 it is
0.098%. A 64-token run therefore cannot show a 0.1% ceiling at all — it can
only pass. `check_resolution` now refuses such a run:

```
--steps 64 resolves divergence no finer than 1.5625%, so it cannot show a
ceiling of 0.1000%; use at least 1000 steps
```

The 64-step receipts below are kept because they were the first measurements
and their hashes are already published. They are labelled as unable to
express the ceiling, and the 1024-step rule run is the one that meets the goal.

## Result — the goal's configuration, argmax-exact rule target, 1024 steps

| | S vs A | Q vs A |
|---|---:|---:|
| differing tokens | 0 / 1024 | **0 / 1024** |
| divergence fraction | 0.000000 | **0.000000** |
| verify rounds | 170 | 170 |
| drafted / accepted | 850 / 850 | 850 / 850 |
| acceptance rate | 1.000 | 1.000 |
| tokens per round | 6.00 | 6.00 |

`pass: speculative_path_is_token_exact: true, quantization_divergence_under_ceiling: true`.
`ceiling_resolution` 0.000977 is below the 0.001 ceiling, so this run can
express the claim and it meets it.

Token accounting: 1024 emitted = 1 prefill anchor + 170 complete rounds of 6
tokens + 3 accepted drafts of a 171st round that `max_tokens` cut before its
bonus token. Those 3 tokens belong to no scored round, the 171st proposal has
no bonus to close it, and `truncated_tail: true` records that. 171 proposals
were observed, 170 were scored.

The drafter is fitted on the transition table MEASURED from the dense target,
so a quantized weight change that moved any argmax would have failed the
comparison. None moved.

## Result — rule target at 64 steps (the first measurement)

| | S vs A | Q vs A |
|---|---:|---:|
| differing tokens | 0 / 64 | 0 / 64 |
| verify rounds | 10 | 10 |
| drafted / accepted | 50 / 50 | 50 / 50 |

64 emitted = 1 anchor + 10 rounds of 6 + 3 truncated-tail drafts (11 proposals,
10 scored). This run cannot express the ceiling, so it shows the path works
and not that the goal is met. It is superseded by the 1024-step run above.

## Result — random micro target, 1024 steps

| | S vs A | Q vs A |
|---|---:|---:|
| differing tokens | 0 / 1024 | **1015 / 1024** |
| divergence fraction | 0.000000 | 0.991211 |
| verify rounds | 1016 | 1015 |
| drafted / accepted | 5069 / 7 | 5064 / 8 |
| acceptance rate | 0.0014 | 0.0016 |
| tokens per round | 1.01 | 1.01 |
| acceptance at draft position 0 | 8 / 1015 | 8 / 1015 |
| acceptance at draft positions 1-4 | 0 / ~1013 | 0 / ~1013 |

Acceptance is 0.14% in **both** arms. The quantization barely changes it: the
drafter already fails on the unquantized weights, so there is no acceptance
left for quantization to remove. Every round pays a full draft and a full
verify forward to advance one token, in both arms. What quantization changes
is the token stream, not the rate: Q separates from A at position 0.

The 64-step version of this run measured the same thing at coarser
resolution: 0 of 304 drafted accepted in both arms, Q 63/64 divergent.

Two properties stack here, and they are not the same:

1. **Acceptance depends on the drafter, not the weights.** The drafter is an
   order-2 Markov table fitted on the whole 2048-token prompt, and the prompt
   is random ids, so it carries no learnable structure to transfer. Both arms
   accept 0.15%, which is the drafter failing, and S proves the loop is not at
   fault.
2. **Argmax depends on the weights.** The quantized target's greedy token
   differs from BF16 at position 0, so the streams separate immediately even
   though the drafter is equally uninformative in both arms.

**This run makes the 0.599x mechanism likely; it does not measure it.** The
0.599x receipt (`receipts/2026-12-29-g24-spec-quant-abba`) fitted its drafter
on a 7-token prompt and used the shipped fixture; this run fits 2048 tokens of
a different prompt. What both share is near-zero acceptance on a target with
no learnable structure, and what this run adds is the control that separates
the loop from the weights.

## Verification run with this change

- `--self-test`: pairing, acceptance, divergence, and the resolution refusal.
  Passes.
- `tests/test_spec_acceptance_profile.py`, 5 tests including an in-process
  patched-mlx-lm run. Passes.
- `tests/test_g24_spec_quant_gate.py`, 14 tests, including exit 5 failing the
  leg and exit 4 still recording. Passes.

## Next

The Apple Silicon number for the goal's configuration comes from the G24 eGPU
leg (`g24-egpu-bench.yml`), which now runs the profile at 1024 steps on the
2048-token rule target after the ABBA benchmark. This container has no Apple
GPU.
