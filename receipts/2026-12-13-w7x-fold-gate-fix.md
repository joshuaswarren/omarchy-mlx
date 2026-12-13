# w7X — fold=0 gate fix: suppress the whole EagerFusionScope plan

Date: 2026-12-13. Lane: w7X. Branch: w7x-fold-gate-fix.
Follow-up to #2323.

## Bug (in #2323, fixed here)

`MLX_OMARCHY_FOLD=0` as merged gated only the `try_eval_eager_fusion`
call site in `eval.cpp`. The `EagerFusionScope` ctor (transforms.cpp via
`mlx-eager-fusion.patch`) still built the fold plan and claims — so
fold-claimed producers could stay lazy while no owner fold dispatched,
and a consumer SIGSEGV'd in `binding()` on a null `VulkanBuffer*`
(`ldr x1,[x1]`, x1=0; gdb frame `dispatch_float_elementwise_to` +352,
`Multiply` count=4096 on Borealis decode @8K).

## Fix

`MLX_OMARCHY_FOLD` now also gates `fused_chain_enabled()` — fold=0
suppresses plan + claims + dispatch = true no-fusion semantics.

## Verification (wheel `+58debd3c`, bf16 ctx8192 greedy)

| leg | t/s | digest | note |
|-----|----:|--------|------|
| Borealis fold=0 | 44.25 | fbb9f471a202 | was SIGSEGV pre-fix |
| Borealis FUSED_CHAIN=0 | 44.37 | fbb9f471a202 | reference clean |
| Borealis fold=1 | 51.24 | fbb9f471a202 | fusion still engages |
| RTX 5060 Ti fold=0 | 32.59 | fbb9f471a202 | half-state was 31.0 |
| RTX 5060 Ti fold=1 | 35.19 | fbb9f471a202 | baseline 35.68-35.69 |

RTX pinned via VK_ICD_FILENAMES + MLX_OMARCHY_ALLOW_NON_APPLE.
All legs greedy token-identical.
