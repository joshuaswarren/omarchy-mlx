
## 2026-12-09 addendum — affine (group-scales) decode GEMV (PR #1985)

`overlay/benchmarks/omarchy/glsl/oqh_decode_affine.comp` + `oqh_decode_affine_parity.cpp`:
the decode GEMV generalized to the `oqh_scales`/`oqh_biases` checkpoint layout —
push-constant `bits` (2/4/8) and `group_size`, per-group `scales*q + biases`
dequant (two rounded ops) in place of the single row `rscale`. Stage A is the
same signed block FWHT. Stage B iterates groups outer / words inner: one packed
u32 load per eight codes, scale pair held in registers per group.

Verified on jwm1 Apple M1 (G13G B1, subgroup 32), `glslc --target-env=vulkan1.3`:
PARITY-OK bit-exact vs the scalar ascending-k host oracle at rows 1/4/8,
K 128/2048/2560, N 256/4096/151936, bits 2/4/8, group_size 64/128.
Median timing: 0.904 ms decode shape (rows=1 K=2560 N=4096, 30 iters,
submit+fence wall) and 12.85 ms lm_head (N=151936) — vs 0.810 / 10.9 ms for the
row-rscale kernel.

Two harness bugs found during bring-up:

- The default `--spv` fallback named the row-rscale `oqh_decode.spv`; a run with
  no `--spv` executed the wrong kernel against the affine descriptor layout —
  it wrote into the `biases` binding (its binding-4 `YOut`) and left `y_out` at
  the memset sentinel. Symptom was "dispatch writes nothing"; cause was the
  harness, not the shader.
- The host oracle must build with `-ffp-contract=off`: g++ -O2's default
  `-ffp-contract=fast` fuses `sc*q + bias` and `acc + x*w` into fmadd on
  aarch64, so the claimed two-rounded-ops reference was contracted and reported
  phantom 1-ulp mismatches. Both parity targets carry the flag in CMake.

GPU-side dequant needs no `precise`: Mesa/AGX does not contract the two-statement
`wq = sc*q; w = wq + bias` chain, and `precise float acc` pins the accumulate as
in the row-rscale kernel.
