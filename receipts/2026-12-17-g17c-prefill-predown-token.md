# G17C Inkling prefill: fused MessageGate pre-down on prefill steps

Date: 2026-12-17. Machine: M5 Max (G17C B1), Borealis Mesa, Omarchy Linux. Model:
Inkling-2-Mini-4bit, 2048-token ladder prompt, prefill step pinned per leg,
allocator peak per leg. Legs ran on the M5 Max test machine under its GPU lock;
arms differ only in the wheel and env.

## Arms

- A: release wheel `2bdb0706` (main before #2534 and this change).
- B: wheel built from head `2412f1f985` (sha256 `31b886a18a515f98`), env unset:
  the shipped route (#2534 gather threshold plus the prefill-only fused pre-down).
- Bg: the same wheel with `MLX_OMARCHY_INKLING_PREDOWN_PREFILL=gemm` (pre + GEMM
  as before): #2534 alone.

Order A B Bg Bg B A, twice, per step. The first B and Bg legs at step 64 ran
cold on the new wheel (184.6 and 167.3 tok/s); the medians absorb them.

## Prefill tok/s (medians)

| Step | A main | Bg (#2534 only) | B (shipped) | B / A | B / Bg |
|---|---|---|---|---|---|
| 64 | 178.51 | 177.85 | 208.65 | 1.169 | 1.173 |
| 128 | 228.38 | 275.44 | 319.29 | 1.398 | 1.159 |
| 256 | 369.32 | 369.92 | 407.06 | 1.102 | 1.100 |

Bg / A: 0.996, 1.206, 1.002, so #2534 moves only step 128 (8 rows per expert).
The fused pre-down adds 1.17x, 1.16x and 1.10x on top at steps 64, 128 and 256.
Allocator peak: B is 0.05 to 0.09 GB above A.

## Ids

- Haiku decode ids `f310dfc6130b8d54` in B and Bg at every step: decode (N = 1) and
  every N < 64 step are untouched.
- 2048-prompt ids at steps 64 and 256: all arms equal A (`62957d6959444357`,
  `ab11aef4911c8dd2`).
- 2048-prompt ids at step 128: A `9434b27ce3d86e7a`, Bg `61ad7aad39b9567b` (the
  gather route, #2534), B `ec44480c149eac42`. The token pre-down accumulates in a
  different order than the matmul, so the fused route is not bit-identical to
  pre + GEMM; at step 128 that moves the argmax of this prompt a second time.
  At steps 64 and 256 the ids did not move.

## Source

Per-dispatch profile (diag wheel, same ladder legs): the decomposed route is 96
`MatmulBF16Coopmat16Nax` per step at M = step, K = 4608, N = 64, 1661 / 1574 /
1560 / 1529 us per dispatch at steps 64 / 128 / 256 / 512.

Legs: per-run directories `arms-s64-20261217-021412`, `arms-s128-20261217-022053` and
`arms-s256-20261217-022555` under `<scratch>` on the M5 test machine (not in this repo).
