# Inkling-2 conv-norm on G13C: split + NormApply as two dispatches

Date: 2026-12-09. Machine: 16-inch M1 Max MacBook Pro (G13C), kernel `7.3.0-2-20261110.1-lab-ARCH`
(`linux-aurora 7.3.0.aurora6-1`), one boot (`29d59f27-2815-48b5-b3a6-52fa71241dd3`). Vulkan drivers: the system
driver `vulkan-aurora 1:26.3.0_devel.20261207.236187.ea19aab59df4-3` and the packaged driver
`omarchy-mlx-vulkan 0.7.54rc3-1`. Model: `mlx-community/Inkling-2-Mini-4bit`, snapshot
`9c0e2960609ba7cb40daf92c6f7bf8ed56e1dd62`. mlx-lm 0.32.0 with the branch's patch series.

## Question

`InklingPostAttnConvNorm` and `InklingPostMlpConvRes` run each decode row as nine split workgroups. By default the
last workgroup of a row also applies the RMS scale (the last-workgroup fold): every workgroup writes its unscaled
slice through a coherent buffer, and the last one reads the full row back and scales it in place. The fold removes
the NormApply dispatch, 96 dispatches per token. Is the fold faster than the split + NormApply pair on G13C?

## Change

`inkling_convres_apply_fused(dev)` keeps the fold as the default, except on G13C, where the split kernel and
NormApply run as two dispatches. `MLX_OMARCHY_INKLING_CONVRES_FUSED=1` or `=0` overrides the default on any device.
The two forms write the same bits: the same partial sums in the same order and the same multiply.

## Results

`cra-test.sh` on the branch wheel `mlx_omarchy 0.32.4.dev202612091440+ffc7a50` (`verified=match`, libmlx.so
`a8e9bcd14f89a6e7`): `decode_steady.py`, 3 prompts, 8 warm tokens, then 5 rounds of 64 greedy tokens per arm. The
arms rotate in one process. Arm A is the default (two dispatches on G13C), arm B is
`MLX_OMARCHY_INKLING_CONVRES_FUSED=1` (the fold). Median ms/token:

| Driver | Prompt | A: two dispatches | B: fold | B / A | Tokens match A |
|---|---|---|---|---|---|
| system | chat | 21.149 | 21.619 | 1.0222 | yes |
| system | code | 21.143 | 21.624 | 1.0228 | yes |
| system | eng | 21.138 | 21.621 | 1.0228 | yes |
| packaged | chat | 21.081 | 21.518 | 1.0207 | yes |
| packaged | code | 21.065 | 21.482 | 1.0198 | yes |
| packaged | eng | 21.057 | 21.490 | 1.0206 | yes |

The dispatch trace counts 1110 dispatches per decode token in arm A and 1014 in arm B, on both drivers. Arm A
runs the split kernels (trace ids 970 and 971) and NormApply (1066); arm B runs the fold kernels (1180 and 1181).

`fold-ab.log` is the same measurement on main's diagnostics wheel (`0.32.4.dev202612090843+diag.ea2f98a`, system
driver), before the default changed: `MLX_OMARCHY_INKLING_CONVRES_FUSED=0` took 0.976-0.977 of the fold's time per
token with the same token ids. The router top-k fold in the same run (`MLX_OMARCHY_INKLING_ROUTER_FUSED=0`) took
1.000-1.002 of the default's time, so that fold stays the default.

## Doctests

`omarchy_sdpa_split_tests` at the branch (ffc7a50) and at main (4f413ce), on both drivers: 36 of 37 test cases
pass on both trees. The test helper `convres_apply_fused` follows the same default, so the dispatch-count checks
expect two dispatches on G13C. The one failure is the same on both trees and both drivers:
`inkling_relative_attention prefill matches the composed float32 reference`, six `CHECK(md == 0.0)` failures with
md from 0.00195 to 0.0078 (`doctest-head-asahi_icd.aarch64.log`, `doctest-base-asahi_icd.aarch64.log`).

## Files

- `cra-build.sh`, `cra-build.log`: the build of both trees, the wheel, and the venv.
- `cra-test.sh`, `cra-test.log`: the doctests and the decode A/B on both drivers.
- `fold-ab.sh`, `fold-ab.log`: the A/B on main's diagnostics wheel.
- `decode_steady.py`: the decode harness (sha256 `039ff6c0...`).

Driver files:

```
system:   /usr/share/vulkan/icd.d/asahi_icd.aarch64.json
packaged: /usr/lib/omarchy-mlx/vulkan/honeykrisp_icd.aarch64.json
```
