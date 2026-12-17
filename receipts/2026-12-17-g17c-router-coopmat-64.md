# G17C Inkling router: prefill scores GEMM from 64 rows

Date: 2026-12-17. Machine: M5 Max (G17C B1), Honeykrisp AGX, Omarchy Linux.
Model: Inkling-2-Mini-4bit. Legs ran on the M5 Max test machine.

## Why

The step-64 prefill GPU profile on main (`5994386f6b`) put
`InklingMoeRouterScoresTileF32` at 10.4 percent of prefill GPU time, about
0.68 ms per dispatch. At step 128 the router already takes the scores GEMM
route (cast + `MatmulDirectF32Nt`, gated at N >= 128 rows) and its whole
router share is 2.1 percent, about 0.13 ms per dispatch. Step 64 never reached
the GEMM route because of the 128-row floor.

## Change

`inkling_router_coopmat_min_rows` (`gather_tile_policy.h`): 64 rows on G17C,
128 elsewhere. `MLX_OMARCHY_INKLING_ROUTER_COOPMAT_MIN_ROWS=<n>` pins the floor
on any part. The router, the scores GEMM and the top-k kernels are unchanged.

## Prefill, one wheel, step 64 (2048-token prompt, 64 generated tokens)

Arms switch behavior with pins on the same wheel and venv. A is main behavior
(`MLX_OMARCHY_INKLING_ROUTER_COOPMAT_MIN_ROWS=128`).

| Arm | tok/s (median) | vs A | 2048-prompt ids | haiku decode ids |
|---|---|---|---|---|
| A: floor 128 | 208.89 | 1.000 | `62957d6959444357` | - |
| B: default (floor 64) | 221.85 | 1.062 | `62957d6959444357` | `f310dfc6130b8d54` |

A B B A, one pass (two legs per arm). Every leg ran under the GPU lock with no
overlapping completions. The router GEMM route changed no id: the 2048-prompt
ids equal the old route's, so no top-k flipped on these prompts. Decode stayed
between 73.7 and 74.7 tok/s; allocator peak moved by under 0.07 GB.

With the dense Q4 64-row tile on as well (a separate change), the step-64
result on the same wheel is 224.23 vs 208.98 tok/s (1.073x, A B B A x2).

## Not measured

Steps other than 64 (the floor change does not touch N >= 128). Score-tensor
equality between the two routes: the GEMM accumulates in a different order from
the scalar tile, so bit equality of the f32 scores is not claimed, only equal
ids on the prompts above.
