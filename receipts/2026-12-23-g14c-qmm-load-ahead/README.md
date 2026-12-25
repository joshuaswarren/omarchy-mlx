# M2 Max (G14C): prefill matmul tiles that read ahead, 6% to 13% faster per kernel, bit-identical

Date: 2026-12-23. Author-Model: anthropic/claude-opus-5-6

**Whole prompts are not timed yet.** The numbers below are kernel times on random inputs in a standalone benchmark. The
whole-prompt comparison is ready (`run.sh abba`) and waits for a quiet machine.

## Change

The four 4-bit prefill tiles that carry most of the M2 Max's prompt time (128-row and 64-row, each for whole and ragged
row counts) get a twin that reads the activation differently:

- **Plain indexing instead of `coopMatLoad`.** From a buffer, `coopMatLoad` redoes 64-bit address math on every load.
- **One 8x8 block ahead of use.** The next block is requested before the current block's multiplies.
- **Few registers.** Only one block and one request are held, and row pointers are computed. The 128-row twins compile to
  103 registers and 1024 threads.

Each output still adds up its products in the same order, so the result is bit-identical. On by default on G14C only.
`MLX_OMARCHY_QMM_LOAD_AHEAD=0` restores the old tiles and `1` opts any part in.

## Kernel speed

`confirm.log`: shipped, first and final loop, interleaved, 8 rounds, two passes in new processes. Gain of the final loop
over the shipped tile:

| Tile | Rows (M) | Pass 1 | Pass 2 |
|---|---|---:|---:|
| 128-row, whole | 2048, 512 (five shapes) | +12.0% to +12.8% | +12.0% to +12.8% |
| 128-row, ragged | 2000, 511 | +10.7% to +11.4% | +10.7% to +11.2% |
| 64-row, whole | 192 | +12.3% | +12.3% |
| 64-row, whole | 64 | +9.4% | +6.4% |
| 64-row, ragged | 100, 127 | +9.8% to +11.4% | +10.4% to +11.7% |

In a mixed prefill profile on this machine, these tiles took about 87% of GPU time (128-row 61%, 64-row 26%).

`screen.log` also holds what did not work: tiles with 256 rows were slower than the final 128-row tile at every shape, and up
to 29% slower than the shipped one.
`first-loop.log` is the first version of the read-ahead loop, which held a whole step of blocks: +4.8% to +5.9% on 128 rows.

## Exactness

- Every output bit matches the shipped tile at 11 shapes in `confirm.log` and at 2047, 1025, 511 and 129 rows in
  `ragged.log`, on both tile sizes.
- `doctest.log`: the new selection and bit-equality tests pass. In the related set of 40 cases, 9 fail on this machine with
  the change on or off, and the same 9 in both, so this change does not cause them.
- All 107 other builds of this shader compile to byte-identical SPIR-V before and after.

## The lane-layout check

Plain indexing needs to know which matrix cells each lane holds, and that is the driver's choice. The twin loads a matrix of
cell numbers once per tile and expects two neighbouring cells of one row. If that is not so, the output is NaN, not a wrong
number. `ragged.log` ends with a build whose check is broken on purpose: every output differs from the shipped tile.
Asking the driver for each cell separately needs no such assumption, but was 5% to 8% slower than the shipped tile in a
separate screen (log not included).

## How it was run

- Apple M2 Max (G14C B1), kernel 7.3.0-2-20261110.1-lab-ARCH, Asahi Vulkan ICD, under the exclusive GPU lock. The host was
  not quiet (load 2 to 4), which is why the arms are interleaved.
- `tile_bench.cpp` times submit to fence and compares every output word. Since these logs were made, it also prints the
  driver build and the `AGX_*` settings, and turns the driver's load hoist on for the M2 Max as MLX does.
- The tests ran on a build of this branch before it was rebased. The rebase brought in two changes from `main`: a one-line
  stride fix in `primitives.cpp` and a new M1 Max default in `device.h`.

```sh
TESTS=<omarchy_matmul_family_tests>  bash run.sh test
PY=<python with this branch's build> bash run.sh abba MODEL...
```

## Which prompts get these tiles

Added 2026-12-24, from the shipped route code run on the CPU with the M2 Max's default settings; no new timing. For layers
at least 2560 wide:

| Rows (M) | Tile the M2 Max picks | Timed above |
|---|---|---|
| up to 127 | 32 rows or fewer, which do not read ahead | the 64-row tile at 64, 100 and 127, which no whole call picks |
| 128 to 1023 | 64-row, reads ahead | 129, 192 and 511 rows |
| 1024 and up | 128-row, reads ahead | 1025, 2000, 2047 and 2048 rows |

- The 128-row gains at 511 and 512 rows are for a tile the default route does not use at that length.
- At 511 rows the 128-row tile was the faster one, with and without reading ahead (`ragged.log`: 4943 against 5236 us, and
  5476 against 5894 us). The switch at 1024 rows comes from whole prompts timed on 2026-11-29
  (`2026-11-29-bey06-g13c-g14c-prefill`), where the 64-row tile won at 511. One kernel shape does not overturn that;
  `MLX_OMARCHY_QMM_COOPMAT_P64_M=256` tests it on a whole prompt.

## Not checked

- Whole-prompt speed.
- Which driver build the kernel times above are from, and whether its load hoist was on. The logs do not say. MLX turns the
  hoist on for the M2 Max; the benchmark did not. Mesa 53ad9af (the build in `packaging/qualified-mesa-commit`) also hoists
  address math and orders loads by first use, which 1650fc1a33 does not. Both change how the shipped and the new tile
  compile, so the gains need a run on the qualified build.
- The fused SwiGLU prefill tiles, which keep `coopMatLoad`.
- Any part other than the M2 Max. The M1 Max uses the same shipped tiles and may gain too.
