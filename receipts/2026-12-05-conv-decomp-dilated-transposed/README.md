# llvmpipe: conv1d k-tap GEMM decomposition — dilated + transposed route qualification

## Summary

Extends the rank-1 conv k-tap GEMM decomposition (OpCost receipt,
ADDENDUM 2) to two shape families it previously excluded: kernel-dilated
forward conv1d and the flipped input-dilated form `mx.conv_transpose1d`
lowers to. This receipt qualifies the route gate only: parity against
the CPU reference and proof that the decomposition (not the im2col or
direct kernel) actually dispatches. Hardware timing evidence for the
transposed shape is collected separately (ABBA bench on M1, jwm1).

## Hardware & Environment

- Host: x86-64 Linux workstation; GPU via llvmpipe (Mesa 22.3.6,
  `VK_ICD_FILENAMES=lvp_icd.x86_64.json`, `MLX_OMARCHY_FOREIGN_ICD=1`,
  `MLX_OMARCHY_ALLOW_NON_APPLE=1`). Route predicates are shape- and
  capability-driven and identical on real parts; llvmpipe exercises the
  same host dispatch code.
- Head: `eb9255998` (`w7Y/m38-convt-gemm`, PR omarchy-mlx#1795).

## Route engagement (last dispatched kernel)

`omarchy::trace::counters().last_dispatched_kernel` after `eval`, probe
built against `.work/build-omarchy/libmlx.a`:

| Op | default scratch cap | `MLX_OMARCHY_CONV_GEMM_MAX_SCRATCH_BYTES=1` |
|---|---|---|
| `conv1d` (k=9, no dilation) | `CopyGeneralU128` (decomp tail) | `MatmulF32` (fallback tail) |
| `conv1d` (k=9, kernel dilation 3) | `CopyGeneralU128` | `MatmulF32` |
| `conv_transpose1d` (k=16, stride 8) | `CopyGeneralU128` | `MatmulF32` |

The decomp arm ends each call on the shared plane-reduce copy
(`CopyGeneralU128`); the fallback ends on the im2col `MatmulF32`. The
kernel switch under the env cap proves the gate, not coincidence.

## Correctness

- `omarchy_conv_gemm_decomp_tests` on llvmpipe: 5/5 test cases, 32
  assertions — including the two new cases at this head:
  - `conv1d gemm decomposition matches cpu reference with dilation`:
    five geometries (dilation 2/3/4, padding 0/same, k 5–9), parity vs
    the CPU backend result.
  - `conv_transpose1d gemm decomposition matches cpu reference`: five
    geometries (stride 2/3/8, k 5/16, padding 0/4), parity vs the CPU
    backend result.
- `omarchy_conv_general_tests` on llvmpipe: 15/15 cases, 3749
  assertions — the wider conv suite is unchanged by the widened gate.
- The scatter index math (`out[t*s + j + pad_lo - (k-1)] += x[t]*w[:,j]`)
  was also validated against a brute-force transposed conv in numpy
  across 12 geometries including the issue's L=80/k=16/s=8.

## Blast radius

This receipt covers only the two newly admitted shapes and only at
correctness + route-engagement level. It does not measure throughput;
the `docs/compatibility.md` row keeps the OpCost citation for the
performance claim on the original unit-dilation window and links this
receipt for the dilated and transposed gates.
