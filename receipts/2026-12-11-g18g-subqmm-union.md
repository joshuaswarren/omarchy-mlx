# G18G gather_qmm subgroup route re-verified on Borealis git-3f330c9770 (union+)

Lab host: M6 Mini, kernel `7.3.0-m6-union+`, boots `c730869a` and `28cb0ae9`.
GPU1 = `Apple M6 (G18G B1)`, driverName Borealis, apiVersion 1.4.363.

Two Borealis builds exist on this box, and libmlx loads a pinned one:
the packaged ICD `/usr/lib/omarchy-mlx/vulkan/honeykrisp_icd.aarch64.json`
(`icd_source=packaged`, `caps.driver_sha=6f9c4c547a`,
`driverInfo = Mesa 26.3.0-devel (git-6f9c4c547a)`) is what mlx picks by
default, while the system ICD reports the newer
`Mesa 26.3.0-devel (git-3f330c9770)`. Runs below name which driver each
measurement actually used; the system build was exercised via
`VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/asahi_icd.aarch64.json`
(`icd_source=override`).

## Gate state before

`gather_qmm_sub_driver_fixed` admitted only `6f9c4c547a` (the post-#1688
aurora-wip build measured in the comment above the gate). The union+ build
`3f330c9770` is unlisted, so every routed-expert affine gather decode on
G18G fell back to the scalar kernel — the fail-closed branch.

## Measurement (packaged driver 6f9c4c547a)

ABBA harness `g18g_4b_abba.py` (subprocess-isolated arms, alternating
pair order, per-context token-id sha16 parity check), model
`mlx-community/Qwen1.5-MoE-A2.7B-Chat-4bit` — the same model the
`6f9c4c547a` admission used. Three pairs, ctx 512, 32 decode tokens,
greedy. This run used the packaged ICD (the box default), so the
loaded driver reported `6f9c4c547a` — the +1019.9% validates that
already-listed build end to end; the system build's evidence is the
doctest battery below.

- Arm A: `MLX_OMARCHY_GATHER_QMM_SUB=1` (subgroup route forced on)
- Arm B: `MLX_OMARCHY_GATHER_QMM_SUB=0` (scalar route)

Result: all 3 pairs `match=True` (tokhash `2723557e9d754b9c` both arms).
Median gen: **15.723 tok/s (A) vs 1.404 tok/s (B), +1019.9%**.
Median pp: 151.2 vs 133.5 t/s (+13.3%). GPU-TIMEOUTS delta 0, no foreign
GPU processes during the window.

Log: m6 `~/scratch/w8G-m6-gpu/logs/w95-g18g-moe-m6-c730869a.{log,json}`
(ticket `lane=lab-w95`, cap 25, appended to `m6-gpu.queue` at position 5).

## Doctest battery on the real system driver 3f330c9770

`omarchy_matmul_family_tests` built on m6 from the pip-wheel objects
under `.work/mlx` prepared at omarchy-mlx commit `13c8597e5` (library
objects identical to head `96124cd29` — the only delta between them is
the test file itself, recompiled at `96124cd29`), doctest v2.4.12, run
with `VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/asahi_icd.aarch64.json` —
probe: `icd_source=override`, `caps.driver_sha=3f330c9770`. Seven gather
cases, 1804 assertions, 0 failures:

- "gather_qmm mxfp4 decode: the subgroup kernel matches the scalar
  kernel and a host reference" — PASS, sub route engaged.
- "gather_qmm nvfp4 and mxfp8 decode: the subgroup kernel matches the
  scalar kernel and a host reference" — PASS, sub route engaged.
- "gather_qmm fp_word direct: Inkling-2-Mini shapes, partial rows,
  nonzero offsets, scalar global scale" — PASS.
- "gather qmm subgroup kernel matches scalar at decode shapes"
  (affine) — PASS, sub vs scalar within 1 ulp.
- "gather qmm 3-bit f16 decode: the direct subgroup kernel matches the
  scalar kernel and the host reference" — PASS.
- "gather_qmm fp subgroup decode gates G18G on the fixed driver" — PASS,
  including the fp-epilogue gate's fail-closed contract on G18G.
- "gather_qmm affine and q3 subgroup decodes gate G18G on the fixed
  driver" — PASS.

Log: m6 `~/scratch/w95-doctest/doctest-head-3f330c9770.log`. The first
system-driver run (six cases, 1790 assertions, log
`doctest-3f330c9770.log`) was built from `.work` objects at
`0a9746574` (`w95/m6-verify` = main + this PR + #2128, same gate code,
pre-rename case names); the run above is at `96124cd29`. An
earlier run on the same driver under the df31859 tree showed the
subgroup word kernel dispatching (`GatherQmmNvfp4W2R2S8BF16`) where the
old-tree test model expected the generic fallback — stale expectation,
resolved by the current-tree model.

## Change

`3f330c9770` joins the `gather_qmm_sub_driver_fixed` prefix set, so
G18G admits the affine (bits 4/2, group 64/128) and 3-bit subgroup
gather-decode routes on this build, and `gather_qmm_sub_fp_driver_fixed`
(the new fp-side set) on the doctest battery above.

## fp-mode route — nvfp4 gather microbench (same box, packaged driver 6f9c4c547a)

`gather_qmm_sub_fp_driver_fixed` is the new fp-side sha set; the #655
fp failure (every output ~2^-125 low) is a distinct signature from the
affine uniform-load defect, so it admits per build on its own
measurement.

Probe `g18g_subfp_probe.py` (mx.gather_qmm, mode="nvfp4", E=32, K=1024,
N=256, g16, bf16, 8 index rows; env arms toggled in-process per call,
300 timed reps after 30 warm) on `mlx-omarchy
0.32.4.dev202612020109+a43a7f9df`:

- `MLX_OMARCHY_GATHER_QMM_SUB_FP=1` vs `=0`: output **bit-identical**
  (max_abs_diff=0, the 2^-125-low signature absent), **2.94x faster**
  (13.8us vs 40.7us per dispatch).
- Second shape (E=64, K=2560, N=768): bit-identical output; both arms
  same time (1.01x) — the route did not engage at that shape; the
  shape coverage question is logged as a follow-up, correctness is
  unaffected (unadmitted shapes keep the scalar kernel by construction).

Note: the microbench ran under the packaged ICD, so its loaded-driver
sha was `6f9c4c547a`; the doctest battery above is the evidence for the
`3f330c9770` fp admission.

## fp-mode battery on the packaged driver 6f9c4c547a

Same doctest binary as above (objects at `13c8597e5`, test TU at
`96124cd29`), run with no `VK_ICD_FILENAMES` override —
`icd_source=packaged`, `caps.driver_sha=6f9c4c547a`. Seven gather
cases, 1804 assertions, 0 failures: the three fp parity cases
above plus the fp gate case (renamed "gather_qmm fp subgroup decode
gates G18G on the fixed driver"), with the subgroup-vs-scalar parity
lines printing in every fp grid — the sub route genuinely dispatched.
Log: m6 `~/scratch/w95-doctest/doctest-head-6f9c4c547a.log`. The first
packaged run (1799 assertions, log `doctest-6f9c4c547a.log`, ticket
`w95-t11-packaged-fp`) was built from `.work` objects at `0a9746574`
plus the `6f9c4c547a` fp admission patch and listed the pre-rename case
name "fp subgroup decode defaults off on G18G"; the run above is at
`96124cd29`.

Scope note: the sha admission covers the fp decode dispatch only. The
swiglu and combine epilogue sites
(`dispatch_gather_qmm_fp_swiglu`/`dispatch_gather_qmm_fp_combine`) take
`gather_qmm_sub_fp_epilogue_default_part`, which keeps the pre-admission
fail-closed default on G18G for every Borealis build until those kernels
are measured; `MLX_OMARCHY_GATHER_QMM_SUB_FP=1` still opts them in for
bisection.

`6f9c4c547a` and `3f330c9770` both join
`gather_qmm_sub_fp_driver_fixed` on the doctest evidence — the
packaged sha matters because it is the ICD libmlx loads by default on
this box. A full
Inkling-2-Mini end-to-end ABBA is pending a boot whose G18G heap fits
the model (the dual-GPU union+ boot exposes 15.36GiB to Borealis vs
the ~15.5GiB the bench needs); the named parity cases stand in for it.
