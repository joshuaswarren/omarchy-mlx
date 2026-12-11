# G18G dense decode admissions on Borealis git-3f330c9770 (union+)

Lab host: M6 Mini, kernel `7.3.0-m6-union+`, boot_id `c730869a-71db-4de0-ad1a-e27c23e8a1d3`.
GPU1 = `Apple M6 (G18G B1)`, driverName Borealis, apiVersion 1.4.363,
`driverInfo = Mesa 26.3.0-devel (git-3f330c9770), Borealis, derived from Honeykrisp`.
Model `mlx-community/Qwen3-4B-Instruct-2507-4bit`, greedy, 64 decode
tokens, ctx 512 and 2048, 5-pair ABBA (subprocess-isolated arms,
alternating order, per-context token-id sha16 parity check) — harness
`g18g_4b_abba.py`, venv `mlx-omarchy 0.32.4.dev20261126…` prod wheel.

Provenance for the tested environment (`scripts/mlx_provenance.py` run
inside the benchmark venv on the lab host):

```json
{
  "dist": "mlx-omarchy",
  "verified": "match",
  "mismatch": null,
  "files": [
    {"path": "mlx/core.cpython-314-aarch64-linux-gnu.so",
     "sha256": "7f08c11b8166602c97b095aa59fc9b590145a9d85030934a7c0ff2c6e3c53423",
     "match": true},
    {"path": "mlx/lib/libmlx.so",
     "sha256": "880d4147ef6e3b170a15bd428952938245c957ceb9471bc097aecf8e3a22d311",
     "match": true}
  ],
  "dist_version": "0.32.4.dev202611262041+57672019b",
  "mx_version": "0.32.4.dev202611262041+57672019b",
  "version_match": true
}
```

## 1. Upfront 3-member multi GEMV (`Q4_UPFRONT` + `MULTI_3M`)

Gate state before: `qmm_multi_upfront_default` admitted G14C/G13G/G16G
but not G18G, and the 3-member trim leg `MLX_OMARCHY_MULTI_3M` was an
env opt-in on every part, so the `R2S8W2UpfrontFast3M` route never ran
on M6.

- Arm A: `MLX_OMARCHY_Q4_UPFRONT=1, MLX_OMARCHY_MULTI_3M=1`
- Arm B: `MLX_OMARCHY_Q4_UPFRONT=0` (default route)

Result: all 5 pairs `match=True` (ctx512 sha `fb4655112e59e156`,
ctx2048 sha `73721f1d9dd7dfc4`, both arms). Median gen:
**+2.16% @512** (33.127 vs 32.426 tok/s), **+1.88% @2048**
(31.607 vs 31.023 tok/s). pp +0.58%/+0.24%. GPU-TIMEOUTS delta 0,
FOREIGN-GPU-USED count 0.

Log: m6 `~/scratch/w8G-m6-gpu/logs/w95-g18g-upfront-m6-c730869a.{log,json}`.

## 2. Norm/RoPE pair folds (`ROPE_NORM_PAIR` + `ROPE_NORM_PAIR_SG128` + `NORM_PAIR128`)

Gate state before: `norm_pair128_default_part` returns false for every
part (the G14C DEC-29 ABBA measured launch savings neutral because
launch overhead is not the G14C bottleneck), and
`rope_norm_pair_sg128_default_part` admits only G16S. On G18G the decode
tape is launch-bound — ~130 us/dispatch average on the Nov-22 timestamp
profile — so the same bit-identical 457->439 dispatches/token fold was
expected to pay here.

- Arm A: `MLX_OMARCHY_ROPE_NORM_PAIR=1, MLX_OMARCHY_ROPE_NORM_PAIR_SG128=1, MLX_OMARCHY_NORM_PAIR128=1`
- Arm B: `MLX_OMARCHY_ROPE_NORM_PAIR=0, MLX_OMARCHY_NORM_PAIR128=0` (defaults)

Result: all 5 pairs `match=True`. Median gen: **+0.35% @512**
(32.755 vs 32.640), **-0.34% @2048** (31.075 vs 31.181) — a null
result, matching the G14C DEC-29 verdict: the saved launches are not
the G18G bottleneck either. (Pair 5's absolute rates collapsed on
both arms — foreign python process appeared at the end of the window;
medians still hold on 4 clean pairs.) The pair folds stay env-opt-in
on G18G; no default change.

Log: m6 `~/scratch/w8G-m6-gpu/logs/w95-g18g-sg128pair-m6-c730869a.{log,json}`.

## Change

- `qmm_multi_upfront_default` admits `G18G`.
- New `qmm_multi_3m_default_part` admits `G18G`; `m3_opt_in` in
  `primitives.cpp` reads it when `MLX_OMARCHY_MULTI_3M` is unset
  (`=0` still disables; `=1` still forces on elsewhere).
