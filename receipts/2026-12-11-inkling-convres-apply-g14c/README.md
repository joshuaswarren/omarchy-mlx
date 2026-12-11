# Inkling-2 conv-norm on G14C: split + NormApply as two dispatches

Date: 2026-12-11. Machine: Apple M2 Max (G14C B1) Omarchy host, kernel `7.3.0-6-1-egpu-ARCH`,
system driver `vulkan-aurora 1:26.3.0_devel.20261207.236187.ea19aab59df4-3` (asahi, driver
26.2.99), packaged driver `omarchy-mlx-vulkan 0.7.50rc2-1`. Model:
`mlx-community/Inkling-2-Mini-4bit`, snapshot `9c0e2960609ba7cb40daf92c6f7bf8ed56e1dd62`.
mlx-lm 0.32.0 with the load-global-scale / biases patch applied to a `/tmp/inkling_env/mlx_lm`
copy of the venv's mlx_lm (stock mlx-lm rejects this checkpoint's `global_scale` tensors and
missing expert biases).

## Question

`receipts/2026-12-09-inkling-convres-apply-g13c` measured the conv-norm split + NormApply pair
faster than the last-workgroup fold on G13C and flipped the default for that part only. G14C
kept the fold. Is the pair faster on G14C too?

## Change

`inkling_convres_apply_fused(dev)` now returns false on G14C as well as G13C, so both parts run
the split kernel and NormApply as two dispatches. `MLX_OMARCHY_INKLING_CONVRES_FUSED=0/1` still
overrides on any device. The two forms write the same bits: same partial sums in the same
order, same multiply.

## Results

`decode_steady.py` on the installed build (`mlx_omarchy 0.32.4.dev202612051235+05026f8`
generation; env-gated arms run the same binary, provenance line in `convres-abba.log`), 3
prompts, 8 warm tokens, 6 rounds of 64 greedy tokens per arm, arms rotating in one process.
Arm A is the default fold, arm B is `MLX_OMARCHY_INKLING_CONVRES_FUSED=0` (split + NormApply).
Median ms/token:

| Prompt | A: fold | B: split pair | B / A | Tokens match A |
|---|---|---|---|---|
| chat | 22.986 | 22.664 | 0.9860 | yes |
| code | 23.006 | 22.690 | 0.9863 | yes |
| eng  | 22.999 | 22.759 | 0.9896 | yes |

Median −1.3% decode, bit-identical tokens every round. Same direction and same magnitude as
the G13C measurement (−2.2%). The split adds one NormApply dispatch per conv-norm site.

`convres-abba.log` is the full run output.
