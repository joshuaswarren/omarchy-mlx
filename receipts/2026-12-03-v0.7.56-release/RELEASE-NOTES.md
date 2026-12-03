# omarchy-mlx v0.7.56

531 non-merge commits since v0.7.55. The headline items:

## Decode and kernel speedups

- MoE expert-combine fused into one dispatch and the DecoderLayer
  residual-norm fused with it: 10.9–14.5x on the expert-combine path
  and 2.8–4.0x on residual-norm (#1678).
- Zero-shared-memory 256-thread `GatherQmmFp4W2R4S8BF16` for NVFP4 and
  MXFP4: +31–40% GB/s and +5.5% decode, 0-ULP against the reference
  (#1672); the specialized xa+scales variant adds +2–10% GB/s and
  +1.8% decode, still 0-ULP (#1677).
- Scalar split-K for one-column right-hand sides
  (`MatmulSplitKVec4F32`), subgroup RMS norm (`FastRmsNormF32Sg128` /
  `Vec4`), and router `argpartition(-k)` with CPU-bucketed
  `lhs_indices`: −15%..−25% end-to-end on the affected serve path
  (#1674).

## Stability

- Interpreter-exit teardown: the thread-local encoder destructor no
  longer synchronizes during TLS teardown, and the env cache reads
  `environ` directly once teardown starts. Both shutdown SIGSEGVs are
  fixed; the standalone repro went rc 139 → rc 0 (#1297, #1308).

## Release tooling

- The release voice gate runs again: raw apostrophes inside the
  offline-proof script's quoted body had eaten its fifth positional
  argument; measured 4 received where 5 are passed, fixed in
  9a89fad90a5.

## Cut

Cut commit and assets recorded in the release receipt at tag time.

## Release verification

`verify-release-assets.py v0.7.56`: VERIFIED — every uploaded asset
matches what the release claims (SHA256SUMS coverage exact, both wheels
stamp 9a89fad90).
Pinned 4-bit decode on the installed aarch64 wheel: `decode 148.15
tok/s over 64 tokens`, prefill 0.238s (reported separately, excluded
from decode), generated_ids sha256:362690e0531479dc (bench_decode.py,
MLX_DISABLE_COMPILE=1, temp 0, prompt "The capital of France is").
