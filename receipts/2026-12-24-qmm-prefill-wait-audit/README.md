# 128-row prefill matmul tile: what still limits it after the load-ahead change

Date: 2026-12-24 UTC. Author-Model: anthropic/claude-opus-5-6

**No GPU ran for this.** It is a reading of the shader, the driver compiler and the logs already in
`2026-12-23-g14c-qmm-load-ahead` and `2026-12-24-g13-qmm-load-ahead`, plus two opt-in tiles that are checked for exact
output on the CPU and not timed.

## Registers: one to spare

The driver gives a shader fewer threads as it uses more registers (`agx_performance.c`): 104 for 1024 threads, 112 for 896,
128 for 832, 136 for 768, 144 for 704, 160 for 640. These tiles run 256 lanes per workgroup, so only whole steps count:

| Threads | Workgroups that fit |
|---|---:|
| 1024 | 4 |
| 768 to 896 | 3 |
| 640 to 704 | 2 |

The fused SwiGLU loops screened for the M1 and M1 Max follow this step exactly. Median gain over the shipped tile, register
counts from the M1 build:

| Loop | Registers | Threads | Workgroups | M1 | M1 Max |
|---|---:|---:|---:|---:|---:|
| v1, whole rows | 147 | 640 | 2 | -6.7% | -6.8% |
| v1, ragged | 151 | 640 | 2 | -6.2% | -6.8% |
| v2, ragged | 139 | 704 | 2 | -3.2% | -3.5% |
| v2, whole rows | 135 | 768 | 3 | +7.3% | +6.8% |
| v3, whole rows | 127 | 832 | 3 | +6.1% | +5.9% |
| v3, ragged | 131 | 768 | 3 | +6.6% | +6.3% |

The 128-row load-ahead tile uses 103 registers. Two more would cost it the fourth workgroup, so any further change has to use
no more registers than it frees.

Shared memory is not what caps it: the SwiGLU tiles use 18 KiB per workgroup and still gain from a third one.

## Waits: two per 64-wide chunk with nothing to cover them

`agx_insert_waits.c` waits for every pending buffer load at each workgroup barrier and at the end of each block. A load cannot
be requested before a barrier and used after it without waiting at the barrier. Each chunk of the K loop has two barriers:

1. The packed weight word, scale and bias are requested at the start of the dequantize phase and used at once.
2. The first activation block is requested after the barrier, with only four shared-memory loads before its first use.

The other 15 activation blocks of the chunk are covered by the multiplies of the block before.

## Tile shape: nothing new to try

256 rows is already measured and slower than the final 128-row loop at every shape. A second weight buffer, to save one of the
two barriers, would double shared memory to 18 KiB per workgroup.

## The new tiles

`-DEARLY_LOADS=1` is the load-ahead tile with both waits covered, without more live values at the multiply peak:

- The last activation block of a chunk has no next block to request. It now requests the next chunk's weight word, scale and
  bias, which take the same four 16-bit registers. The last four multiplies cover them.
- The first activation block is requested before the dequantize stores, which cover it.
- The last chunk reads its own weights again through a clamped index. A branch would end the block and force the wait.

Whole and ragged 128-row GM=4 tiles only. No part uses them by default; `MLX_OMARCHY_QMM_LOAD_AHEAD=2` selects them.

## Checks

- 115 of 117 builds of `qmm_coopmat.comp` compile to byte-identical SPIR-V before and after. The other two are the new ones.
- The new builds pass `spirv-val`, with the same seven barriers and the same device capabilities as the load-ahead tiles.
- `tests/test_qmm_coopmat_lanes.py` runs the real shader source on the CPU, 256 lanes in lockstep with bounds-checked buffers.
  Shipped, load-ahead and new tiles return the same bits for whole, ragged, single-chunk, batched and empty (K = 0) shapes.
  Three broken versions are caught: an unclamped weight read, stale weights and a stale activation block.
- The first version of the new tiles read the weights before checking for K = 0, past the end of an empty buffer. Another lane
  found it by reading; the CPU harness reproduced it, and the K = 0 shapes now cover it.

## What to look at on a Mac

`screen.sh` builds the arms and runs them. Bar, as for the M1: no differing bit, and at least 2% faster than the load-ahead tile
at every shape in both passes. Before timing, compare registers and threads for the two loops:

- More than 104 registers means the fourth workgroup is gone, and the new loop should be expected to lose.
- `agx_pressure_schedule.c` may move the last four multiplies above the weight loads, which would undo the first change. The
  loads must come before those multiplies in the disassembly.

One more candidate, not built: the ragged 64-row tile uses 107 registers and gets 896 threads, seven workgroups instead of
eight. Its weight, scale and bias row pointers are one per-lane value plus three constants, so one register pair could replace
three.

## M2 Max screen: fail (2027-01-01)

`screen.sh` on the Apple M2 Max (G14C), exact PR-head sources, two passes, bit-identical
output everywhere. `early` vs `ahead` medians per shape, pass 1 / pass 2:

| shape | pass 1 | pass 2 |
|---|---:|---:|
| `fm 2048 12288 4096` | +1.69% | +1.78% |
| `fm 2048 4096 12288` | +2.82% | +2.86% |
| `fm 512 12288 4096` | +1.96% | +1.64% |
| `fms 2000 12288 4096` | -1.01% | -0.87% |
| `fms 511 12288 4096` | -0.81% | -1.03% |

Registers (`AGX_MESA_DEBUG=shaderdb`): `fm_early` 103 gprs / 1024 threads, `fms_early`
107 gprs / 896 threads. The ragged tile crosses the 104-register occupancy step and loses
the fourth 256-lane workgroup.

## Iteration on the register question (2027-01-01)

Twelve shader variants were compiled and screened on the same device to answer the
review's "reduce the Shift-M early tile to <= 104 gprs" item. Findings:

- The 107 gprs are the drain's shifted-row state. Dropping the output-once skip
  (`row >= min_row`) entirely puts `fms_early` at 103 gprs and passes the bar
  (+2.30/+2.40 and +2.34/+2.35 at the two ragged shapes), but the overlapped rows of the
  final tile are then stored twice, which the output-once contract and the CPU harness
  forbid. It is not a deliverable; it is the proof of causality.
- Every legal skip variant measured costs more: recomputing the skip from `row_base`
  (111 gprs), a matrix-only tail predicate (115 gprs), or per-row tail predicates
  (115 gprs, loops no longer unrolled cleanly).
- A natural-grid ragged twin with per-request guarded A pairs instead of the shift
  compiles to 127 gprs: the runtime guards defeat the loop unrolling the `A_AHEAD`
  schedule depends on (36 loop immediates vs 4). The shifted design exists precisely to
  keep the multiply loops compile-time static.
- Moving the scale/bias request to the second-to-last multiply block (full coverage,
  103 gprs) is the best legal schedule for `fm`: +1.90/+1.99 at `fm 2048 12288 4096`,
  +2.98/+2.95 at `fm 2048 4096 12288`, +2.05/+1.90 at `fm 512 12288 4096` — an
  improvement over the head (+1.69/+1.78, +2.82/+2.86, +1.96/+1.64) but still below the
  +2.00% bar at two of three Full-M shapes. With the skip restored it costs the ragged
  tile 111 gprs, so it cannot help `fms`.
- `fm` at N = 12288 caps around +1.9% for weight-ahead alone: the A-side traffic of a
  12288-wide matrix dominates there (halving the per-chunk barrier count with a
  `STEP_K = 128` experiment moved `fms` past the bar but not `fm`, and it is a different
  tile, outside this PR).

Conclusion: within this tile design there is no legal variant at or under 104 registers
for the ragged twin, and the Full-M twin lacks margin at N = 12288 shapes. The ragged
weight-ahead tile needs a redesign that keeps the multiply loops compile-time static
without carrying shifted row state through the multiply peak. The PR stays draft.

## Not checked

- The unit tests on Apple hardware.
