# B60 causal-skip for the Xe16 big attention tiles: bit-identical, +2.0 to +2.6%, below the 3% gate

Receipt only. The candidate is `candidate.patch` in the directory of the same name; it is not applied to main. Raw logs and scripts are there too.

## Finding

On the Arc Pro B60 the bf16 attention composition (QK^T matmul, causal softmax, PV matmul) runs its two
matmuls on `MatmulBF16CoopmatXe16T256`. `dispatch_matmul` only sets the causal shortcut bits (flags 8 / 16,
aux_size = key length - query length) for the rb, sdpa and f32 coopmat kernels, and the Xe16 kernels do not
read them, so both matmuls compute the full square even though the softmax stores exact zeros for every
masked column and never reads the scores there.

Candidate: `matmul_coopmat_xe16_big.comp` honours the same two bits as `matmul_coopmat.comp`
(bit 3: skip output tiles whose columns all lie past every row's last valid key; bit 4: stop the 64-wide K-group
loop after the last group any row of the tile reaches, the probabilities beyond it being exact zeros), and the
host sets them for `MatmulBF16CoopmatXe16`. The 32x32 Xe16 build ignores the bits and keeps computing the full
product, which stays correct. Kill switch in the patch: `MLX_OMARCHY_NO_XE16_CAUSAL_SKIP=1`.

## Parity

`sdpa_bits.py`: causal bf16 `mx.fast.scaled_dot_product_attention` at 9 shapes (q/k = 512/512, 1024/1024,
1024/2048, 1024/4096, 777/1801, 1000/1000, 300/2300, 129/129, 2048/2048; 32 or 16 query heads, 8 kv heads,
head dim 128), output hashed per case and overall:

| arm | overall sha16 |
|---|---|
| default (skip on) | 8181e697986a7fe0 |
| `MLX_OMARCHY_NO_XE16_CAUSAL_SKIP=1` | 8181e697986a7fe0 |
| `MLX_OMARCHY_NO_MATMUL_XE16_BIG=1` (32x32 build) | 8181e697986a7fe0 |

Every per-case hash is identical across the three arms (`bits-*.txt`). End to end, `ids_sha256_16` is
identical on every ABBA leg (logs below). The skip assumes finite V (a skipped zero-probability times an
infinite V would have produced a NaN); the existing rb and coopmat skips make the same assumption.

## Attention micro (`sdpa_time.py`, median of 20, 32 q heads, 8 kv heads, d=128, causal)

| q / k | skip on | off (two runs) | delta |
|---|---|---|---|
| 1024 / 1024 | 2.06 ms | 2.33, 2.29 ms | -11% |
| 1024 / 2048 | 3.30 ms | 3.54, 3.61 ms | -8% |
| 1024 / 8192 | 11.90 ms | 12.23, 12.28 ms | -3% |

## Strict ABBA (1 warmup + B A A B x3, medians of 12 legs, A = default, B = kill switch), Arc Pro B60

Qwen3-4B-4bit, `prefill_bench.py --step 0`, patched mlx-lm chunking (chunk cap 1024):

| N | B tok/s | A tok/s | delta | ids_sha256_16 |
|---|---|---|---|---|
| 512 | 1663.25 | 1696.53 | +2.00% | 28d442e7712961ed |
| 2048 | 2151.44 | 2207.70 | +2.61% | e6502041557613ef |
| 4096 | 2125.72 | 2170.78 | +2.12% | d6d852beb8420ff7 |
| 8192 | 1662.95 | 1664.56 | +0.10% | 3a1806509dd5d968 |

Qwen3.8-9B-4bit (hybrid: a quarter of the layers are full attention):

| N | B | A | note |
|---|---|---|---|
| 2048 | 1407.62 | 1411.24 | +0.26%, ids c3f56a0529a0f6fa |
| 4096 | contaminated | contaminated | two runs (`cs-9b.log`, `cs-9b-rerun.log`) had legs between 817 and 1461 tok/s on both arms from a co-tenant job on the host; medians (-24%, -7.5%) are noise, the unaffected legs sit at 1443-1461 on both arms, ids 9060bbcbe4c398fd identical |

## Why this is not proposed default-ON

The default-ON gate for prefill work is +3.0% per N. The 4B result clears it at none of the four N, and the
shape of the gain says it cannot: the skip removes the masked triangle of each 1024-row chunk, which is at most
half of the chunk's own 1024 key columns and a shrinking share of the chunk's total key length as the context
grows (chunk 2 at N=2048 is 25% of that chunk's work, the later chunks at N=8192 about 6% or less). Attention
matmuls are 15.2% of busy time at N=2048 (see `receipts/2026-12-18-b60-9b-prefill-profile`), so the ceiling at
N=2048 is about 3% of the run and the measured 2.6% is most of it. The 9B model is neutral as expected.

If the gate is relaxed for bit-identical changes, the patch is ready: one shader file, one host line, a kill
switch, parity above. A larger attention-time share (a model that is all full attention, a larger chunk cap)
would raise the gain; the matmul's own tile size also sets how much of the diagonal is skipped (256-row tiles
skip less than 128-row tiles would).

## Reproduce

`abba.sh` with `ARM_B_ENV=MLX_OMARCHY_NO_XE16_CAUSAL_SKIP=1`, `VENV`, `MODEL`, `BENCH=prefill_bench.py`,
`GUARD_DIR`, `NS`; the wheel is a release build of main plus `candidate.patch`.
`python sdpa_bits.py` once per arm for the hashes.
