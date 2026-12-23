# w7X — MLX_OMARCHY_FOLD kill switch + fold on/off ABBA (RTX 5060 Ti)

Date: 2026-12-13. Lane: w7X. Branch: w7x-fold-killswitch.
Head: `f03cd56ad8af4673a5960044938f9b79ee680446`
Device: RTX 5060 Ti (0001:09:00.0, nvidia 620.73.04), 16-inch M1 Max host.

## What

`MLX_OMARCHY_FOLD=0` disables eager fold fusion at the single call site in
`eval.cpp` (`try_eval_eager_fusion`). Default unset/!=0 = unchanged behavior.
Observability toggle — like `MLX_OMARCHY_REPLAY_AUDIT`: makes fold fusion's
net e2e contribution directly measurable and gives a one-env rollback if a
fold ever corrupts output.

## Device pinning note (important)

Default Vulkan selection on the 16-inch M1 Max host is the packaged Borealis ICD (M1 Max).
RTX runs REQUIRE `VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/nvidia_icd.json`
+ `MLX_OMARCHY_ALLOW_NON_APPLE=1`. First ABBA attempt silently ran on
Borealis — caught via live `nvidia-smi` (0% util). Verified device inside
the run: `NVIDIA GeForce RTX 5060 Ti 620.73.04`, 100% util / 10.1 GiB /
143 W during decode.

## ABBA — bf16 decode, Qwen3.8-9B-mlx-4Bit, ctx8192, greedy, RTX 5060 Ti

| leg | fold | t/s   | digest       |
|-----|------|-------|--------------|
| A1  | on   | 35.68 | fbb9f471a202 |
| B1  | off  | 31.21 | fbb9f471a202 |
| B2  | off  | 30.80 | fbb9f471a202 |
| A2  | on   | 35.69 | fbb9f471a202 |

- **Fold fusion = +14.2% / +15.9% e2e** (~4.7 t/s) on RTX bf16 decode.
- Parity: all 4 legs greedy token-identical — fusion semantics-preserving.
- Conclusion: fusion earns its keep; the ~3.6ms/step `fusion_check` window
  is dominated by REAL fold `eval_gpu` dispatch work (the fused ops
  executing), not probe overhead (~0.15ms/step, `role_prefilter` already
  exits non-members with one `TapeIndex::find`). A dense verdict table
  would recover ~1% — dropped as not worth a PR.

## Side finding — fold=0 segfaults on Borealis

`MLX_OMARCHY_FOLD=0` + same driver on the default Borealis device (M1 Max)
SIGSEGVs during decode (EXIT=139, dumped core); fold=1 on Borealis is fine
(50-53 t/s). The unfused fallback path crashes on that driver — worth
investigation; means eager fusion is currently load-bearing on Borealis.
Not reproduced on RTX (fold=0 ran clean both legs).
