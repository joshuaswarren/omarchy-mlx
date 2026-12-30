# MLX_OMARCHY_LSE_ARGREDUCE_PREFETCH: flag read at the wrong push-constant word

2026-12-23. Apple M1 (G13G B1), kernel 7.3.0-6-1-ARCH, vulkan-aurora
1:27.0.0_devel.20261216.243640.bd50f401232-1, glslc 2026.4. Base `707032122`.

C++ writes `ComputeParams::flags` at push-constant word 14.
`logsumexp_suffix.comp` and `argreduce_suffix.comp` declared it at word 9, which
is `aux_size` and always 0 for these dispatches. So both kernels always ran the
prefetch walk, on every part and for every value of the flag. That includes the
G13 parts whose default asked for the legacy walk.

The fix declares the full layout and turns prefetch on for every part, which is
what every part ran before.

GPU check, raw shaders, flags written at word 14 only, as C++ does:

- Bits: old kernels, fixed kernels with prefetch and fixed kernels with the
  legacy walk agree on 2400 of 2400 rows per kernel. bf16, f16 and f32, widths
  257, 4096, 8192, 31999 and 248320, one and three rows, four seeds, ten input
  classes including NaN payloads, infinities and signed zeros.
- The flag now works. bf16, 248320 columns, median of 20 samples on a host that
  was not idle, so read the ratios only:

| Kernel | Old, legacy asked for | Fixed, default | Fixed, `=0` |
|---|---:|---:|---:|
| LogSumExp | 104.5 us | 104.5 us | 322.5 us |
| ArgMax | 78.6 us | 78.6 us | 211.6 us |

`tests/test_push_constant_layout.py` compares every shader block with the C++
struct. It fails on the base for exactly these two shaders. One shader whose
block has preprocessor branches is skipped.

The "-5%" for `PREFETCH=0` in `receipts/2026-12-12-g13g-2b-decode-wall-sweep.md`
compared two identical configurations.

Author-Model: anthropic/claude-opus-5-6
