# KV stage12 codec vectorization — ABBA receipt

`omarchy_mlx/kv_stage12.py` (Workbook #262): the lossless 12-bit BFloat16 KV
staging codec. `pack_words`/`unpack_words` ran per-word *and* per-byte Python
loops over every staged sample; `pack_bf16_bits`/`unpack_bf16_bits` added a
dict lookup plus `struct.pack`/`unpack` round-trips per element.

## Change

- `pack_words`: validates via one `np.asarray` pass (exact legacy error
  semantics: first out-of-range code, same message; a per-element `int()`
  fallback preserves coercion/error behavior for non-numeric input), then
  packs two words -> three bytes with vectorized shifts.
- `unpack_words`: `floor(len*8/12)` availability check (identical
  "need N words, buffer holds M" error), then extracts words pairwise from
  3-byte groups.
- `pack_bf16_bits`: `uint16`-indexed `bits -> word` LUT (built from `_grid()`)
  instead of per-element dict lookups; identical first-bad
  `NotAStagingValueError` message.
- `unpack_bf16_bits`: `word -> bf16 bits` LUT built from the scalar
  `word_to_bf16_bits`, fused onto the array unpack core (no intermediate
  Python list).
- `_pack_words_ref`/`_unpack_words_ref`: the original scalar loops, kept as
  the ABBA legacy arm and the parity-test oracle.

## Bench (Jarvis 6-core, `bench_stage12.py`)

262144 staged samples per call, 4 codec ops per rep, byte/int parity
asserted every rep, ABBA-ordered, median of 7:

| arm    | median      |
|--------|-------------|
| scalar | 801.73 ms   |
| vector | 58.79 ms    |
| speedup| **13.64x**  |

Per-op best-of-5 at 131072 samples: pack_words 24.3->4.0 ms (6.1x),
unpack_words 25.9->3.5 ms (7.4x), pack_bf16_bits 45.9->4.6 ms (10.0x),
unpack_bf16_bits 111.0->~9 ms (~12x after the LUT fusion).

## Parity

26/26 `python -m unittest tests.test_kv_stage12` green, incl. new
`TestVectorizedParity`: randomized pack/unpack twins, trailing-buffer and
short-buffer error-text twins, first-bad-code error twins, generator /
coercible input twins, NaN-word -> 0x7FC0, off-grid `NotAStagingValueError`
message twins.
