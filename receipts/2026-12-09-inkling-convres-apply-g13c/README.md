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
md from 0.00195 to 0.0078 (`doctest-head-asahi_icd.aarch64.log`, `doctest-base-asahi_icd.aarch64.log`). Since
#1830 that test runs the 8x8x8 relative-attention kernel on this part but still expects the composed route's exact
bits; commit d9d174b (#1996) fixes the test, and it passes 37 of 37 on both drivers (`rec-test.log`).

## Rejected variant: the fold recomputes the row

Commit 22464dc changed both fold kernels: the split workgroups write only the
residual, the new conv state and their sum-of-squares partial, and the last workgroup recomputes the row from the
read-only inputs and writes the scaled row once. Only the partials and the ticket stay coherent. Its doctest
(the fold and the pair write the same bits on every output, at L = 1 and L = 3) passed on both drivers.

`rec-test.sh` on the 22464dc wheel (`0.32.4.dev202612091451+22464dc`, libmlx.so `8b4124e19f3cb807`), same
harness and arms as above. Arm B is now the recomputing fold. Median ms/token:

| Driver | Prompt | A: two dispatches | B: recomputing fold | B / A | Tokens match A |
|---|---|---|---|---|---|
| system | chat | 21.149 | 22.765 | 1.0764 | yes |
| system | code | 21.138 | 22.670 | 1.0725 | yes |
| system | eng | 21.143 | 22.662 | 1.0719 | yes |
| packaged | chat | 21.033 | 22.542 | 1.0718 | yes |
| packaged | code | 21.036 | 22.523 | 1.0707 | yes |
| packaged | eng | 21.058 | 22.559 | 1.0713 | yes |

The recomputing fold costs 7.1-7.6% against 2.0-2.3% for the coherent fold. One workgroup recomputing the
2304-channel row costs more than reading the row back through the coherent buffer.

The same run had a third arm, `MLX_OMARCHY_GATHER_FP_COMBINE=1` (default off). It replaces 44 expert
down-projection gathers and 44 combines per token with 44 fused dispatches of 72 workgroups each
(`GatherQmmNvfp4L8S8CmbBF16`), and the 16 message-gate X3 dispatches per token fall back to 24 R2 and 16 R64
dispatches: 1090 dispatches per token, 1.019-1.025 of the default's time on both drivers, with the same token ids.

## Files

- `cra-build.sh`, `cra-build.log`: the build of both trees, the wheel, and the venv.
- `cra-test.sh`, `cra-test.log`: the doctests and the decode A/B on both drivers.
- `fold-ab.sh`, `fold-ab.log`: the A/B on main's diagnostics wheel.
- `rec-build.sh`, `rec-build.log`, `rec-test.sh`, `rec-test.log`: the recomputing fold, the test fix, and the
  combine-fold arm.
- `decode_steady.py`: the decode harness (sha256 `039ff6c0...`). It prints whether each arm's tokens match arm A
  and exits 0 either way.
- `check_digests.py`: exits 1 unless each given log holds at least one decode run, and every run exited 0, holds
  exactly one row for every arm, scored round and expected prompt (`chat`, `code`, `eng`: the harness's prompts),
  and emitted one token digest per prompt across all arms and rounds (`--allow ARM` exempts an arm that is
  expected to change tokens). `python3 check_digests.py cra-test.log rec-test.log fold-ab.log` prints OK for all
  five runs and exits 0. It exits 1 on `/dev/null`, on a two-arm, five-round header with one row, on a run
  without a `decode exit` line or with `decode exit 1`, on a duplicated row, on a run without its `chat` rows, and
  on a run where an arm changed the tokens.

The runners read the work directory from `WORK`; the logs show it as `<work>`. `cra-test.sh` as committed also
stops on a failed decode and runs `check_digests.py` on both decode logs before it writes its completion marker;
the run that produced `cra-test.log` did not have these two gates, and its decodes and its log pass both.

Driver files:

```
system:   /usr/share/vulkan/icd.d/asahi_icd.aarch64.json
packaged: /usr/lib/omarchy-mlx/vulkan/honeykrisp_icd.aarch64.json
```
