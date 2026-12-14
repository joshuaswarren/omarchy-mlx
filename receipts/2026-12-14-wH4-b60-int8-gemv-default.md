# Arc Pro B60 default for Int8 GEMV batch and gather GEMV

Both paths were opt-in on BMG after #2383 and #2388. Matched ABBA on an
Arc Pro B60 (BMG G21), Intel ICD pinned, wheel built from main `33668348`
plus the default-gate change. Off is `MLX_OMARCHY_INT8_GEMV_BATCH=0` and
`MLX_OMARCHY_GATHER_INT8_GEMV=0`. On is `=1`. Digests are uint16 views of
the output. Every row matched.

## int8_matmul, group 64, K=2560

| case | off us | on us | speedup | ULP |
|---|---:|---:|---:|---|
| M=1 N=2560 | 1747.8 | 479.3 | 3.65x | 0 |
| M=1 N=4096 | 1448.2 | 501.3 | 2.89x | 0 |
| M=1 N=9728 | 1893.0 | 543.2 | 3.48x | 0 |
| M=1 N=4096 swiglu | 2370.8 | 526.4 | 4.50x | 0 |
| M=2 N=4096 | 1449.8 | 579.0 | 2.50x | 0 |
| M=3 N=4096 | 1460.3 | 623.8 | 2.34x | 0 |
| M=4 N=9728 | 1900.0 | 815.0 | 2.33x | 0 |
| M=5 N=4096 | 1452.4 | 743.7 | 1.95x | 0 |
| M=6 N=4096 | 1463.5 | 761.0 | 1.92x | 0 |
| M=7 N=4096 | 1438.2 | 938.1 | 1.53x | 0 |
| M=8 N=4096 | 1457.0 | 1061.9 | 1.37x | 0 |

## gather_int8_matmul, group 64

| case | off us | on us | speedup | ULP |
|---|---:|---:|---:|---|
| rows=1 E=16 N=2048 K=2048 | 930.7 | 477.5 | 1.95x | 0 |
| rows=1 E=32 N=4096 K=2048 | 948.1 | 493.1 | 1.92x | 0 |
| rows=8 E=16 N=2048 K=2048 | 3305.8 | 557.0 | 5.94x | 0 |
| rows=8 E=32 N=2048 K=2560 | 3019.0 | 568.5 | 5.31x | 0 |
| rows=16 E=16 N=2048 K=2048 | 4861.8 | 646.8 | 7.52x | 0 |
| rows=32 E=16 N=2048 K=2048 | 6491.5 | 826.5 | 7.85x | 0 |
| rows=64 E=16 N=2048 K=2048 | 4042.3 | 1161.0 | 3.48x | 0 |

Default admission matches the AMD range: batch `1 <= M <= 8`, gather
`1 <= rows <= 64`. M=8 is a smaller win (1.37x), not a loss. Kill switch
`=0` still takes the old path. With the env unset, the B60 dispatched
`Int8MatmulGemvBatch1Op` and `GatherInt8MatmulGemvOp`.
