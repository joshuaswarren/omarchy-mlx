# EXL3 SLC prefill: the host dispatch wiring plan (stage 7)

The kernel set on this branch (`shaders/exl3_slc_*.comp`) and the host
sequence that drives them, mirroring the upstream's inkling2 host
(`experts_exl3_prefill_2d.zig`, `experts_exl3_prefill_slc.metal` + the
upstream receipts). One note per launch: the shader, the workgroups, the
push constants, and what the previous launch produced.

## Descriptor marshaling (host side, once per model load)

`TfExl3Expert` (the upstream exl3_projection.metal layout, 72 bytes) is
marshaled into an 18-uint-per-expert device array:

| slot | field | fill |
|------|-------|------|
| 0,1 | trellis | byte offset of the expert's trellis >> 2 (uint words into the bound trellis buffer) |
| 2,3 | su | word offset into the lut buffer |
| 4,5 | sv | word offset into the lut buffer |
| 6,7 | bias | word offset into the lut buffer (the fp16 words) |
| 8,9 | tile_k_stride | bytes (the shader shifts >>2 to words) |
| 10,11 | tile_n_stride | bytes |
| 12 | halves | 8 (the FAST=8 port guards on this) |
| 13 | codebook | the shader shifts <<16 for the LUT region |
| 14,15 | su_signs, sv_signs | bit-packed sign words |
| 16 | has_bias | 0/1 |
| 17 | reserved | 0 |

The lut buffer holds the codebook halves (uint16) with the codebook
regions at `codebook << 16`.

## Launch sequence per batch

1. `exl3_slc_plan` — 1 workgroup of 256 (128 key-count lanes + the
   reductions). In: counts, members. Out: the meta sections (IND_GATH..,
   B_EXPS, B_EOFF, B_INFO, B_WORK, COLD_WORK) — the section strides are
   the Metal's chain (NB*MAX_B_EXP for B_EOFF/B_INFO, NB*MAX_WORK for
   COLD_WORK). The host passes `b_max_exp = 6`, `b_max_work = 160`,
   `cold_max_work = 1016`, `hot_thresh` from the measured split point.
2. `exl3_slc_cold2d_compact` — 1 workgroup of 32. In: counts. Out: the
   EXL3_2D sections (OFFSETS_WORD 1016, WORK_WORDS 8, MAX_WORK 1016,
   SWIGLU_ARG 1152) and the gu/down/swiglu grid headers.
3. `exl3_slc_deq` — (n/128, 8 k-slices, B pairs). Out: w_batch
   (fp16 halves packed as uint pairs).
4. `exl3_slc_gather_batch` — (pairs/8). Out: x_batch (uvec4 rows).
5. `exl3_slc_hot_gemm` x3 — (n/128 tiles, B_WORK rows), mode 0 gate,
   1 up+swiglu, 2 down. In: x_batch, w_batch, desc(+desc_d), counts,
   g_eoff, meta. Out: rg_batch (bf16), dx_batch (fp16), down_bf (bf16).
6. `exl3_slc_cold2d` — (down_tiles, cold work rows) for each cold expert
   tile; consumes the trellis directly. Out: sums (fp32, the [rows, n]
   partial sums at exp_off destinations).
7. `exl3_slc_cold_down` — (n/128, cold work rows). In: sums_d, desc_d,
   counts, meta at COLD_WORK. Out: down_bf rows at (exp_off+g0+r).
8. `exl3_slc_combine` — (n/128, rows/4). In: down_bf, ids, gammas,
   inv_pos. Out: the final bf16 output.

## Validation bar before the PR

- [x] `glslangValidator --target-env vulkan1.3` clean on all 8 (every
  commit so far; the coopmat pair on jwm1's glslang 16.6, the rest also
  on the studio's 12.0).
- [x] Full `-V` compile + `spirv-val --target-env vulkan1.3` on the
  compiled SPIR-V for all 8 on jwm1 (2026-12-04): compile=0, val=0 for
  every kernel.
- The unit tests: the decode fixtures (the known trellis words -> the
  known weights, bit-exact vs the Metal reference tables), the plan's
  section writes (the golden meta images), and the combine's route
  order (the nibble sort vs a CPU reference).
- The M5/M6 ABBA (the performance gate) after the PR, per Main.

## Out of scope for this PR (stated honestly)

- The generic 4/6-half decode paths (the FAST=8 subset only).
- The kv-bits bench arm (the harness flag gap).
- The dispatch C++ lands against this doc in stage 7b; the spirv-val +
  the unit tests in stage 7c.
