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

## Not checked

- Speed, register count and thread count of the new tiles.
- The unit tests on Apple hardware.
