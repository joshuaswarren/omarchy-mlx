# B60: zero-barrier subgroup softmax for bf16 rows of 513..4096 elements

Author-Model: anthropic/claude-sonnet-5-5

## Change

`dispatch_softmax` admitted the zero-barrier subgroup-32 kernel (`fast_softmax_sg.comp`) only for rows of at most 512
elements. Prefill attention softmax rows are the key length of a chunk (1024..4096 at the mlx-lm chunk cap), so they
fell to `softmax_suffix.comp` with its 16 barriers per row. The shader already supports longer rows (every pass
re-reads the row) and reduces in the scalar kernel's exact tree, so the change is the host gate only:

- bf16, `row_length <= 4096`, `output_size >= 512`, Intel device: `FastSoftmaxBF16Sg`.
- `MLX_OMARCHY_SOFTMAX_SG_WIDE=0` restores the scalar kernel above 512 elements (arm B below); `=1` admits other parts.
- f32/f16 and rows of at most 512 elements are unchanged. No shader or kernel-table change.

## Profile that selected it

Qwen3-4B-4bit, prefill N=2048, diagnostics wheel (per-dispatch overhead, shares not timings): `SoftmaxBF16` 7.8% of
GPU busy time (35 calls, about 1.03 ms each, ~32k rows of ~2032 elements), after the qmm tile 53.5% and the Xe16
attention matmul 15.2%.

## Bit identity

`check_softmax_bits.py`: 100 cases (rows 512 and 2048, widths 513..4096 including non-multiples of 32, unit /
wide-range / tiny inputs, rows with a masked `-inf` tail, rows that are `-inf` except one element). SHA-256 of the
output bits per case, default build vs `MLX_OMARCHY_SOFTMAX_SG_WIDE=0`: all 100 equal
(`softmax_bits_wide_on.txt`, `softmax_bits_wide_off.txt`). End to end, every ABBA leg of both arms has the same
`ids_sha256_16`.

## Kernel micro

`softmax_micro.py`, bf16, 32768 rows x 2032, steady state: 1.49 ms (default) vs 1.76 ms (`..._WIDE=0`), -15%.

## Strict ABBA (1 warmup + B A A B x3 per N, median of 6 legs per arm)

Arc Pro B60 (BMG G21), `prefill_bench.py --step 0`, one wheel, one venv, default mlx-lm chunking. A = default,
B = `MLX_OMARCHY_SOFTMAX_SG_WIDE=0`. Logs: `abba-4b.log`, `abba-9b.log`; legs: `abba.sh`.

| Model | N | B tok/s | A tok/s | A vs B | ids |
|---|---|---|---|---|---|
| Qwen3-4B-4bit | 2048 | 2174.58 | 2243.44 | +3.17% | identical |
| Qwen3-4B-4bit | 4096 | 2064.17 | 2154.72 | +4.39% | identical |
| Qwen3-4B-4bit | 8192 | 1649.81 | 1678.86 | +1.76% | identical |
| Qwen3.8-9B-4bit | 4096 | 1457.12 | 1456.62 | -0.03% | identical |
| Qwen3.8-9B-4bit | 8192 | 1439.44 | 1440.92 | +0.10% | identical |

Reading:

- Gain tracks the share of full-attention softmax. Qwen3-4B (all layers full attention) clears the +3.0% gate at
  N=2048 and 4096. The 9B model is mostly gated-delta layers with few softmax calls: neutral, no regression.
- N=8192 is +1.76% because chunks whose key length exceeds 4096 keep the scalar kernel (cap below).
- The change is measured against the build at base 8c5fbad1fe; the PR base differs only by an unrelated mlx-lm
  allocator-cache change.

## Limits and negatives

- Cap 4096, not higher: with the cap raised to 16384, Qwen3-4B N=8192 failed twice with the discrete-GPU allocation
  guard (working set 25.6 GB over the limit) while the same build passes with the cap at 4096. Cause not found; the
  cap stays where it is measured safe.
- Two attempts to cache the row (as packed bf16 bits) in 128-lane workgroups instead of re-reading it were rejected:
  a register cache of 64 words per lane spills (SIMD32 holds ~32 live 32-bit values) and ran ~100x slower
  (180 ms per call); a workgroup-memory cache (32 KB per workgroup) ran 4.75 ms vs 1.76 ms scalar. Neither is in
  this change.
- Qwen4-35B-A3B was not profiled: no MLX checkpoint on this host.

## Reproduce

```
python3 check_softmax_bits.py > on.txt; MLX_OMARCHY_SOFTMAX_SG_WIDE=0 python3 check_softmax_bits.py > off.txt; diff on.txt off.txt
VENV=... MODEL=... BENCH=prefill_bench.py GUARD_DIR=... ARM_B_ENV=MLX_OMARCHY_SOFTMAX_SG_WIDE=0 NS="2048 4096 8192" LOG=abba-4b.log bash abba.sh
```
