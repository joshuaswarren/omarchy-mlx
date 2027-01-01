# G24 per-step acceptance and quantization divergence (PR #3282)

2027-01-01, lane cez/876cc457. `scripts/spec_acceptance_profile.py` profiles
the merged DFlash2 + layerwise mixed path (PR #3117) on one fixed 2048-token
prompt. Three arms in one process, one wheel:

| Arm | Weights | Decode |
|---|---|---|
| A | BF16 | plain greedy, the reference stream |
| S | the same BF16 weights | DFlash2 suffix drafting |
| Q | layerwise mixed oQ3e 4/8-bit + one STQ-4 `pair1-w16-v1` expert bank | DFlash2 suffix drafting |

S against A is the control that makes the claim possible. Both arms run
byte-identical weights through different loops, so divergence there is a
draft/verify defect and the run exits 4 before it scores the quantized arm.
Q against A is the quantization number, held under a 0.1% ceiling.

Host and boot identifiers, local paths and process listings are redacted.
`SHA256SUMS` covers every file here; the numbers are unmodified.

## Provenance

- `mlx-cpu` 0.32.5 (`mlx 0.32.5 mx=0.32.5 verified=match`), x86_64 CPU oracle
  container, kernel `7.0.14-37-pve`. **Not** an Apple Silicon device number:
  both receipts record `valid_for_comparison: false`.
- `mlx-lm` 0.32.0 with this tree's `patches/` series applied by
  `scripts/apply-mlx-lm-patches.sh`; harness at commit `3450df84a` (dirty).
- `MLX_TEST_UPSTREAM_CPU=1`, `MLX_OMARCHY_DFLASH2_KERNELS=0`. The STQ-4 bank
  ran on the documented CPU inverse shim (`install_stq_cpu_inverse`), which
  reconstructs the bank through `tests/stq4_fixture.unpack_reference`.
- Loaded binaries verified against the wheel RECORD before any number was
  emitted: `core.cpython-311-x86_64-linux-gnu.so=sha256:488b7b2df84f738d`,
  `libmlx.so=sha256:2ce0d7cd60baff1e`.
- Micro Inkling-2 target from `tests/test_mlx_lm_inkling2_load.micro_model_args`
  at hidden 128 (STQ packs 128-wide tiles), random init at seed 0, float32.
  The DFlash2 drafter is `load_dflash2` defaults (quant_bits 8, group 64).
- Commands:
  - `python3 scripts/spec_acceptance_profile.py --prompt-tokens 2048 --steps 64 --rule-target --out profile-rule-2048.json`
    (exit 0)
  - `python3 scripts/spec_acceptance_profile.py --prompt-tokens 2048 --steps 64 --out profile-random-2048.json`
    (exit 4, a recorded negative result)

## Result — the goal's configuration, argmax-exact rule target

| | S vs A | Q vs A |
|---|---:|---:|
| differing tokens | 0 / 64 | **0 / 64** |
| divergence fraction | 0.000000 | **0.000000** |
| first differing index | — | — |
| verify rounds | 10 | 10 |
| drafted / accepted | 50 / 50 | 50 / 50 |
| acceptance rate | 1.000 | 1.000 |
| tokens per round | 6.00 | 6.00 |
| acceptance at each draft position | 1.0 x5 | 1.0 x5 |

`pass: speculative_path_is_token_exact: true, quantization_divergence_under_ceiling: true`.
The drafter is fitted on the transition table MEASURED from the dense target,
so a quantized weight change that moved any argmax would have failed the
comparison; none moved. The remaining 5 tokens of the 64 are the prefill
anchor and a truncated tail: the stream ends inside an accepted run, whose
proposal has no bonus token, so `truncated_tail: true` and that proposal is
not scored as a round.

## Result — random micro target (the 0.599x mechanism)

| | S vs A | Q vs A |
|---|---:|---:|
| differing tokens | 0 / 64 | **63 / 64** |
| divergence fraction | 0.000000 | 0.984375 |
| verify rounds | 63 | 63 |
| drafted / accepted | 304 / 0 | 304 / 0 |
| acceptance rate | 0.000 | 0.000 |
| tokens per round | 1.00 | 1.00 |

This is the measured shape behind the 0.599x B/A ratio in
`receipts/2026-12-29-g24-spec-quant-abba`: 304 drafted tokens, none accepted.
Every round pays a full draft and a full verify forward to advance one token,
so the speculative path is strictly slower than plain decode. S — identical
weights, same loop, no quantization — is token-exact, which rules the
draft/verify machinery out as the cause.

Two separate causes stack here, and they are not both quantization:

1. **Acceptance.** The drafter is a Markov suffix model fitted on the 7-token
   prompt. Against a random-init micro target there is no transferable
   structure, so no proposal ever matches. The merged path's cost model
   assumes acceptance.
2. **Argmax.** Once the quantized target runs, its own greedy tokens differ
   from BF16 at position 0, so the streams separate immediately even though
   the drafter is equally uninformative in both arms.

The goal's attribution holds where it can be tested cleanly: on a target
whose argmax is stable by construction, quantization alone moves nothing,
which is what a kernel-versus-precision question needs. On an arbitrary
target, a loss of acceptance is expected from an unfitted drafter, and the
0.599x ratio is that cost, not evidence of a kernel defect.

## Verification run with this change

- `--self-test`: pairing, acceptance and divergence assertions. Passes.
- `tests/test_spec_acceptance_profile.py`, 5 tests including an in-process
  patched-mlx-lm run. Passes.
- `tests/test_g24_spec_quant_gate.py`, 13 tests including the leg-body
  invocation order. Passes.

## Next

The Apple Silicon number for the goal's configuration comes from the G24
eGPU leg (`g24-egpu-bench.yml`), which now runs the profile on the 2048-token
rule target after the ABBA benchmark. This container has no Apple GPU.
