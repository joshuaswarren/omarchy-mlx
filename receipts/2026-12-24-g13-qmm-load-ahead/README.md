# M1 (G13G) and M1 Max (G13C): prefill matmul tiles with plain activation reads, 6% to 13% faster per kernel, bit-identical

Date: 2026-12-24 UTC. Author-Model: anthropic/claude-opus-5-6

**Whole prompts are not timed.** The numbers below are kernel times on random inputs in a standalone benchmark.

## Change

The M2 Max got prefill tiles that read the activation with plain indexing instead of `coopMatLoad`
(`2026-12-23-g14c-qmm-load-ahead`). This measures them on the M1 and the M1 Max and adds two that did not exist:

- **`N1` tile** (inputs of 8192 and wider, the MLP down projection): the same loop as the other tiles.
- **Fused SwiGLU tile** (gate and up projection in one dispatch): plain reads at the point of use, not one block ahead.

Each output still adds up its products in the same order. `MLX_OMARCHY_QMM_LOAD_AHEAD=0` restores the old tiles.

## Kernel speed

Gain over the shipped tile, lowest and highest of all shapes in both passes:

| Tile | M1 | M1 Max |
|---|---:|---:|
| 128 rows | +6.5% to +11.5% (confirmation run) | +6.3% to +9.5% |
| `N1`, 128 rows | +11.6% to +13.3% | +6.6% to +10.1% |
| Fused SwiGLU | +6.0% to +6.7% | +5.6% to +6.3% |
| 64 rows, K64 | not used by default | +7.1% to +9.5% |

The shipped tile against itself stayed within 1.0% on the M1 Max and within 0.6% in the confirmation run.

The M1 Max does not run the fused SwiGLU tile today, so that row has no effect there yet.

## The 128-row tile missed the bar once on the M1

The bar was set before the first run: no differing bit, and at least 2% faster at every shape in both passes. In
`g13g-run1.log` the 128-row tile gained 8.3% to 12.1% in eight cells but lost 3.6% at 512 rows and 0.5% at 511 rows in
pass 2. The shipped tile against itself read -4.4% and -3.5% in the same two cells, and every arm was slower than in
pass 1, so something disturbed the machine. I registered one longer run (24 rounds instead of 8) with the same bar as the
last word. It passed at every shape (`g13g-confirm.log`).

## What did not work

Fused SwiGLU tile, both parts:

- One block ahead, weight blocks held: 6.1% to 7.2% slower. The driver drops it from 832 to 640 threads.
- One step ahead: 6.5% to 7.7% faster on whole tiles, 2.7% to 3.6% slower on ragged row counts, which is the usual case.

`screen_arms.diff` holds both loops.

## Exactness

- Every output word matches the shipped tile at all shapes, in all passes, on both parts.
- Four kernels with the lane-layout check broken on purpose are caught on both parts.
- The four new builds are byte for byte the SPIR-V that was measured.
- All 111 earlier builds of this shader compile to byte-identical SPIR-V before and after (`raw/spirv-identity.log`; the
  two it lists as different are the new SwiGLU builds, which the old source does not have).

## Driver statistics (M1, `raw/g13g-shaderdb.log`)

| Tile, whole rows | Instructions | Registers | Threads |
|---|---:|---:|---:|
| 128 rows | 637 to 592 | 99 to 103 | 1024 |
| `N1` | 631 to 586 | 99 to 103 | 1024 |
| Fused SwiGLU | 1392 to 1333 | 119 to 127 | 832 |

On ragged rows the new SwiGLU tile drops from 832 to 768 threads and is still faster.

## How it was run

- M1 (G13G B1), kernel 7.3.0-6-1-ARCH, `libvulkan_aurora.so` sha256 `c45a3a68...`. M1 Max (G13C C0), kernel
  7.3.0-6-2-egpu-ARCH, `libvulkan_asahi.so` sha256 `d85408e6...`. Both under the exclusive GPU lock.
- The machines were not idle (load 2 to 3 and 5 to 6), which is why the arms are interleaved.
- `tile_bench.cpp` times submit to fence and compares every output word.

```sh
bash build_arms.sh
DEVICE="Apple M1 (G13G"                           bash run_tiles.sh   # g13g-run1.log
DEVICE="Apple M1 (G13G" CONFIRM_T128=1 ROUNDS=24  bash run_tiles.sh   # g13g-confirm.log
DEVICE="Apple M1 Max" T64=1                       bash run_tiles.sh   # g13c.log
bash stats.sh
python3 spirv_identity.py CMakeLists.txt OLD.comp NEW.comp
```

## Not checked

- Whole-prompt speed.
- The unit tests on Apple hardware. The benchmark loads the same SPIR-V but not through MLX.
- The new SwiGLU and `N1` tiles on the M2 Max, where they stay off.
