# Eager Sigmoid→Multiply tail extension + lazy interiors — G13C receipt

Follow-up to `receipts/2026-12-06-g13c-eager-sigmul/` (merged #1884).

## Measurement metadata

- **Hardware**: Apple M1 Max (G13C), 64 GB unified memory.
- **Kernel**: `7.3.0-2-20261110.1-lab-ARCH` (Arch Linux ARM).
- **Driver**: Borealis (asahi ICD), `Mesa 26.3.0-devel (git-a47a8a6766)` —
  package `mesa-aurora 1:26.3.0_devel.20261201.234660.a47a8a6766b-1`.
- **Wheel under test**: `mlx-omarchy 0.32.4.dev202612061742+d8b02cf84` built
  from branch `w99/eager-sigmul-tail`; measured `libmlx.so` sha256 prefix
  `219c126506415b48`.
- **Model**: `mlx-community/Qwen4-35B-A3B-oQ4e-mtp`, HF snapshot revision
  `1818a053e7a73515b84be7661dd628c4db7e375f` (oQ4e group-32 affine quant).
- **Device reopen**: each measured arm ran in a fresh process; the backend
  reopened the device cleanly every run (system `asahi_icd.aarch64.json`).
- **Baseline arm**: same profiled run on the post-#1884 build
  (`q4-sigC-1`); identical prompt, temp=0, 8 generated tokens.
- **Arm provenance** (both arms' profiles record a `meta.wheel` field):
  - Baseline `q4-sigC-1.ndjson`: `meta.wheel` =
    `0.32.4.dev202612061742+d8b02cf84` — the wheel as installed, built
    from main @ `d8b02cf84` (post-#1884). Its `libmlx.so` sha was not
    separately recorded and the installed lib has since been replaced;
    the lib bytes are reproducible by rebuilding the wheel at
    `d8b02cf84`.
  - Candidate `q4-sigD-1.ndjson`: `meta.wheel` shows the **same** stamp,
    but the venv's `libmlx.so` had been replaced in place by a lib
    built from `w99/eager-sigmul-tail` (the lazy-interior state;
    landed as `5ee968083`, squash-merged `1ba6bf2cc`), measured
    sha256 prefix `219c126506415b48`. The wheel string is baked at
    wheel-build time and does not track a swapped `.so`, so identical
    stamps here are expected and do not imply identical libraries.
    The profile `meta` line is the only build-stamp record; the arm
    difference is established by the dispatch census below (848
    `SiluBF16` dispatches exist only under `lazy_interior`).

## What ships

Two scan/interpreter changes in `fused_chain.cpp`:

1. **Tail extension**: after pairing a `σ→mul` tail, a lone unclaimed
   `Multiply` consumer of that tail registers as `output_mul` and the tail
   becomes `gate_mul` — `mul(σ(a),b)*c` folds to one 3-node `FusedChain`
   dispatch (the swiglu member shape; no interpreter changes).
2. **`lazy_interior` role flag** (serialized through `RoleTmpl`):
   scans that admit only tape-private interior members skip intermediate
   materialization. Required for correctness on 3-leaf programs — the
   generic kernel binding 2 is `LeafCOrFirstIntermediate`, so a 3-leaf
   chain has no free slot for intermediates — and profitable on 2-node
   chains: the `x*σ(x)` silu shape now reaches the dedicated `SiluBF16`
   kernel (`!materialize_intermediates` gate) instead of the generic
   interpreter, and the σ scratch buffer write disappears everywhere.

## Dispatch census (8 generated tokens, same prompt)

| arm | total `d` | FusedChainBF16 | SiluBF16 |
|-----|----------:|---------------:|---------:|
| #1884 (on) | 20,971 | 2,463 (all 2-instr) | 0 |
| this PR (on) | 20,971 | 1,615 (all 2-instr) | 848 |

Dispatch count is unchanged: 848 two-node chains moved to the dedicated
silu kernel. On this model the σ→mul→mul tail pattern does not occur —
0 three-instruction chains — so the extension adds coverage with no
regression, not a dispatch delta.

## GPU time (dispatch t0→t1 sums, profiled arm)

| kernel set | dispatches | total | avg |
|-----------|-----------:|------:|----:|
| FusedChainBF16 (#1884) | 2,462 | 31.15 ms | 12.65 µs |
| FusedChainBF16 + SiluBF16 (this PR) | 2,463 | 26.47 ms | 10.75 µs |

≈ −4.7 ms GPU per 8 tokens (~0.6 ms/tok) from the dedicated silu kernel,
plus eliminated σ-intermediate buffer writes on every folded chain.

## Correctness

- Greedy decode output identical to the #1884 arm.
- Synthetic `mul(σ(a),b)*c` in all three operand orders bit-exact on/off
  (bf16 memcmp); each chain = 1 `FusedChainBF16` dispatch.
- Retained interior multiply (`eval(inner, out)` with `inner` held)
  refuses the tail extension and materializes correctly (bit-exact).
- `omarchy_fused_chain_tests`: 5/5 sigmoid-mul cases pass; suite 90/98
  with the same 8 pre-existing environment-gated failures as main
  (e.g. `sdpa online rope default: G13G is off` expects a G13G board).

## Repro

    MLX_OMARCHY_EAGER_SIGMUL=1 MLX_OMARCHY_GPU_PROFILE=/tmp/prof.ndjson       PYTHONPATH=<build-lib>:/tmp/py-stubs /usr/lib/omarchy-mlx/venv/bin/python       harness.py   # mlx_lm.load(Qwen4-35B-A3B-oQ4e-mtp) -> generate(8 tok)
