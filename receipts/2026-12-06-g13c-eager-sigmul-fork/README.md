# Eager sigmoid fork fold — mul(σa, σb) sibling branches — G13C receipt

Follow-up to `receipts/2026-12-06-g13c-eager-sigmul-tail/` (merged #1888).

## Measurement metadata

- **Hardware**: Apple M1 Max (G13C), 64 GB unified memory.
- **Kernel**: `7.3.0-2-20261110.1-lab-ARCH` (Arch Linux ARM).
- **Driver**: Borealis (asahi ICD), `Mesa 26.3.0-devel (git-a47a8a6766)` —
  package `mesa-aurora 1:26.3.0_devel.20261201.234660.a47a8a6766b-1`.
- **Wheel under test**: `mlx-omarchy 0.32.4.dev202612062052+diag.1bb94c6`
  (diagnostics build) from branch `w99/eager-sigmul-fork` @ `1bb94c673`;
  wheel `libmlx.so` copied over the venv lib path. Installed lib verified
  byte-identical to the wheel member, sha256
  `0481c0c214c53f0cba30b1a752a6e5a6c0933dcd0bbd339850df8deb10919414`.
- **Model**: `mlx-community/Qwen4-35B-A3B-oQ4e-mtp`, HF snapshot revision
  `1818a053e7a73515b84be7661dd628c4db7e375f` (oQ4e group-32 affine quant).
- **Baseline arm**: same profiled run on the #1888 lib (`q4-sigD-1.ndjson`;
  provenance caveats for that arm's `meta.wheel` stamp are documented in
  the sigmul-tail receipt — the baseline lib is a `d8b02cf84`-stamped
  scratch build of the lazy-interior state, sha256 prefix
  `219c126506415b48`). Identical prompt, temp=0, 8 generated tokens.

## What ships

A `fork` member kind in the eager fused-chain fold:

- `EagerStep::fork` — a second tape-private `Sigmoid` feeding the same
  `Multiply` joins the chain as a sibling interior member instead of
  dispatching alone (serializes through `RoleTmpl.step`, so plan-cache
  replay and its `lazy_interior` revalidation cover fork members).
- `FusedChain::try_add` operand resolution generalised from "previous
  member's register" to "any earlier member's register" — the shader ABI
  was already positional (`regs[i]`); the linear-only constraint lived in
  C++. Fork programs emit `a=reg0, b=reg1` for the join member.
- σ/fork members create-or-join their group chain: sibling σ evaluation
  order is scheduling order, not tape order, so either σ may arrive first.
- The `!inserted` arm of the chain-creating step now `evaluate_tail`s the
  live chain before erasing (removes the orphan-members path where
  already-marked members could lose their buffers).
- Composes with the σ→mul→mul tail extension (`σa*σb*c` = 4 members,
  3 leaves, inside `kMaxChainLeaves`/`kMaxChainInstrs`).

## Dispatch census (8 generated tokens, same prompt)

| arm | total `d` | FusedChainBF16 | SiluBF16 | CastBF16F32 |
|-----|----------:|---------------:|---------:|------------:|
| #1888 lib | 20,971 | 1,615 | 848 | 325 |
| this PR | 20,646 | 1,615 | 848 | 0 |

−325 dispatches per 8 tokens (≈ −41/token). `FusedChainBF16` count is
unchanged: every `mul(σa,σb)` site already folded its head σ→mul pair
into a chain; the fork absorbs the sibling σ's materialization
(the `CastBF16F32` family, 325 → 0) into the same chain.

Unrelated noise: four `QmmPrefillCoopmat*` kernel names appear under a
different variant suffix between arms with identical counts
(118/119/160/117) — kernel-selection naming churn, not a count change.

## GPU time (dispatch t0→t1 sums, profiled arm)

| kernel set | #1888 lib | this PR |
|-----------|----------:|--------:|
| FusedChainBF16 | 21.11 ms | 21.30 ms |
| SiluBF16 | 5.35 ms | 5.38 ms |

GPU time is at parity — the fold removes 325 tiny cast dispatches and
their barriers (submit-side cost), not chain work. Saving is dispatch
overhead, not kernel time.

## Correctness

- Synthetic `mul(σa,σb)`, `mul(σa,σb)*σc`, `mul(σa,b)` bit-exact
  env on/off (bf16 memcmp) through the diagnostics wheel; each fork =
  1 `FusedChainBF16` dispatch; `swiglu-roles=3`/`=4` register and
  replay via `cache=hit`.
- Retained-fork-sigmoid (`eval` with a σ held) refuses the fold and
  materializes correctly.
- `omarchy_fused_chain_tests`: 8/8 sigmoid-mul cases pass including the
  new fork bit-exact and retained-fork cases; suite 101 cases / 8
  failures / 3091 assertions — identical to the base build's
  device-gated flake set (e.g. `sdpa online rope default: G13G is off`
  expects a G13G board).

## Repro

    MLX_OMARCHY_WHOLE_BUNDLE_DIR=<bundle> scripts/build-wheel.sh --diagnostics
    # install wheel libmlx.so over venv path, then:
    HF_HUB_OFFLINE=1 Q4MODEL=mlx-community/Qwen4-35B-A3B-oQ4e-mtp \
      PYTHONPATH=<mlx-pkg>:<q4-mlxlm> MLX_OMARCHY_EAGER_SIGMUL=1 \
      MLX_OMARCHY_GPU_PROFILE=/tmp/prof.ndjson \
      <venv>/bin/python /tmp/q4run.py
