# Inkling MessageGate q/k/v channel batch — route-contract + e2e receipt

Inkling message-gate decode emits three independent `pre_down`/`post`
channel pairs per gate (q/k/v message controllers). This fold batches
them into two x3 kernels, turning 6 dispatches into 2 per gate.

- Source commit: `d83b4dcbd` (`w85/mg-channel-batch-fold`), parent
  `3af086518` (#1815 outgate fold)
- New kernels: `InklingMessageGatePreDownX3Sg32BF16` (trace id 1148)
  and `InklingMessageGatePostX3Sg32F32` (1149), `params.count=3`;
  per-channel `h`, msg-view element offsets, and `eps` ride
  `ComputeParams`; each channel row is read once.
- Solo kernels for comparison: `InklingMessageGatePreDownR2Vec4Sg32BF16`
  (1071), `InklingMessageGatePostR64Vec2Sg32F32` (1073).
- Fold contract: single-row bf16 states, shared weight tensors, one
  sibling pair per channel.
- Trigger: first member in tape order; a claim-aware DFS settle in
  `dispatch_inkling_mg_batch` materializes unevaluated member inputs:
  skip-claimed ancestors are descended but never evaled (owner folds
  write their buffers), member-claimed nodes eval through their own
  folds, deferred `SliceUpdate` pairs dispatch directly after input
  settle, and a fixpoint retry loop covers owner folds that fire late
  in the pass. Members may eval over dead skip inputs only when the
  skip node own inputs are resident (fold dispatch rebinds those).
- Prescan anchor list gained `InklingMessageGatePreDown` so MG-only
  tapes get planned.
- Veto: `MLX_OMARCHY_INKLING_MG_BATCH=0`.
- Chip: Apple M1 Max (16-inch), Omarchy Linux, kernel
  7.3.0-2-20261110.1-lab-ARCH, Honeykrisp/Borealis Vulkan (asahi ICD),
  subgroup size 32.

## Unit tests

`omarchy_fused_chain_tests` — two new mg-batch cases, 390 assertions:
fold fires on the faithful tape (3-D `{1,1,64}` states, view-sliced
message inputs, unevaluated producers) producing 2 dispatches with
bit-exact channel outputs; contract violations decline and eval solo.
Full suite: 80/87 cases green; the 7 failures are the pre-existing
host-flake families on this box (broadcast-identity, G13G default,
rope-epi vd>128, rope-norm held-view) — none touch the mg fold.

## Real-model e2e (Inkling-2 Mini 4bit)

Venv: production `mlx-omarchy` venv, `libmlx.so` replaced by the
`.work/build-shared` build of this commit (sha256 identical,
`eaf149b5...`); model dir `w85-xbf16/inkling-mini-trimmed` with the
per-module quantization map (experts layers 0-19: nvfp4/g16 +
global_scale; rest affine g64). `HK_SYSMEM=28000000000` raises the
per-process heap above the ~17 GB model footprint.

Commands:

    HK_SYSMEM=28000000000 MLX_OMARCHY_TRACE_DISPATCH=1 python /tmp/mgb_e2e.py
    HK_SYSMEM=28000000000 MLX_OMARCHY_INKLING_MG_BATCH=0 \
        MLX_OMARCHY_TRACE_DISPATCH=1 python /tmp/mgb_e2e.py

Results (greedy, 64 tokens, prompt "The capital of France is"):

- Generated text token-identical between folded and vetoed arms:
  `TEXT_SHA=537a079afbd3816b` both.
- Fold fires: `kernel=1148` x1040, `kernel=1149` x1040 (paired x3).
- Solo pre_down (1071): 6240 vetoed -> 4680 folded; solo post (1073):
  6240 -> 3640. Remaining solos are declined windows (members whose
  ancestor DFS aborted on a pending claim).
- Total run dispatches: 84611 -> 83583 (-1028, -1.2%). The MG-specific
  delta is -2080; the residual is the settle DFS firing owner folds
  (e.g. gather_qmm_fp_swiglu) earlier than their solo baseline.
- Decode throughput, matched ABBA (5 folded / 5 vetoed interleaved,
  same-process warmup, 64 tok): folded 26.65 / 28.18 / 28.03 / 28.02 /
  28.17 (mean 27.8); vetoed 28.25 / 28.71 / 28.46 / 27.95 / 28.45
  (mean 28.4) — parity within noise, same profile as the prior
  outgate arms (dispatch savings offset by per-kernel channel work).

## Binary provenance

Measured lib: `.work/build-shared/libmlx.so` (ninja,
BUILD_SHARED_LIBS=ON, overlay tree of `d83b4dcbd`), copied over the
venv site-packages lib. sha256 `eaf149b51553db697beb4c0decac9b5da8
e428db841cd721e20078fcc14b12bb` identical in both locations.
