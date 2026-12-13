# w7X — MLX_OMARCHY_FOLD kill switch + fold on/off ABBA (RTX 5060 Ti)

Date: 2026-12-13. Lane: w7X. Branch: w7x-fold-killswitch.
Head: `f03cd56ad8af4673a5960044938f9b79ee680446`
Device: RTX 5060 Ti (0001:09:00.0, nvidia 620.73.04), jw16mbp1-linux.

## What

`MLX_OMARCHY_FOLD=0` disables eager fold fusion at the single call site in
`eval.cpp` (`try_eval_eager_fusion`). Default unset/≠0 = unchanged behavior.
Purpose: observability — lets an ABBA measure fold fusion's net e2e
contribution, and gives a one-env rollback if a fold ever corrupts output.

## Why

`fusion_check` timing wraps the WHOLE `try_eval_eager_fusion` call — including
`dispatch_*_fold` → `prim->eval_gpu` real dispatch work for ~177 member nodes
(gemv=128, ropes, swiglu) on the Qwen3.8-9B decode tape. The pure role-probe
fraction is ~0.15ms/step (~1%) since `role_prefilter` already exits
non-members with one `TapeIndex::find`. The earlier "26% of host work"
attribution conflated instrumentation + real fold work; a dense verdict table
over `node.id()` would only recover the probe fraction — not worth a PR.

## Verification plan

- Parity: fold on vs off must be greedy token-identical (fusion is
  semantics-preserving).
- ABBA: `sealkv_e2e.py` bf16 arm, ctx8192, interleaved legs, RTX 5060 Ti.

## Results

PENDING — wheel `+f03cd56ad` build in flight.
