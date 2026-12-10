# Head GEMVs past 65535 workgroups (#2089) and the encoder grid guard

A 4-bit vocabulary head with more rows than 65535 workgroups cover lost its last rows on two levels. The head
routes clamped their own workgroup count at the dispatch, and `CommandEncoder::dispatch_compute_pipeline` clamped
every grid dimension again. #2089 fixed the head routes. #2096 makes the encoder refuse such a grid for a kernel
that maps each workgroup to fixed rows. A kernel that strides over `gl_NumWorkGroups` keeps the clamp.

Hardware: a 13-inch M1 MacBook Pro (G13G) and a 16-inch M1 Max MacBook Pro (G13C), kernel 7.3.0-6-1-ARCH,
vulkan-aurora 26.3.0_devel.20261207, linux-aurora 7.3.0.aurora6. Release wheels and the battery binaries were built
on the 13-inch M1 (`rb-build.sh` is in `receipts/2026-12-10-g13c-top1-gemv-head/`, `bb-build.sh` is here). Each run
checks the loaded `libmlx.so` against its wheel (`scripts/mlx_provenance.py`).

## #2089: the head routes

`tests/test_greedy_word_grid_limit.py` plants the best row at 599000 of a 600000-row, K 64 head and forces the
8-column 2x4 geometry with the R2S32 and R2S16 picks off (75000 workgroups).

| Build | One-row head, rows past 524280 | Two-row head | Greedy token | `workgroup-256` simulation |
|---|---|---|---|---|
| main 65f7181f | - | - | 57186 | - |
| #2089 first commit ae85dade (rebased later as f4217b48) | - | - | 57186 (composed) | - |
| main 3af3f7ff | rel. error 0.999, argmax 57186 | NaN | 57186 | no refusal, rows dropped |
| #2089 at 2cae65f2 | match, argmax 599000 | match | 599000 (composed) | not in the test yet |
| #2089 at b921aa68 (merged as 05b33c9a) | match, argmax 599000 | match | 599000 (composed) | one-row and greedy heads refuse by name; two-row head matches |

- `gg-test.sh` ran the first two rows (`gg-test2.log`, `gg-grid-venv-gg{m,f}.log`): the greedy op composed as
  intended, and the composed head dropped the same rows.
- `gg-test3.sh` ran the last three (`gg-test4.log`, `gg3-*.log` at 2cae65f2; `gg-test5.log`, `gg4-*.log` at
  b921aa68). The committed copy is the b921aa68 version; the 2cae65f2 run took the same steps with its own SHA
  and ran the test file directly instead of through pytest. Heads that fit keep the word route: N 32768 and 151936
  at K 2560 return the reference token with `stats[2]` non-zero (`gg_fits_probe.py`), and
  `test_greedy_fused_identity.py` passes.

## The encoder grid guard

Pipeline creation reflects whether the SPIR-V decorates `BuiltIn NumWorkgroups`. Past 65535 on any dimension, a
kernel that reads it runs on the clamped grid as before, and a kernel that never reads it is refused by name.
`glslc` builds of `qmm_vec.comp` with the word GEMV's defines carry no `NumWorkgroups`; `elementwise.comp` carries
it.

Runs of the guard at fd21a3a0, which is the #2096 diff (merged as 40e88423) applied on main 3af3f7ff:

- Standing M1 battery on the 13-inch M1 (`bb-test.sh battery`, `eg-bat3.log`): no output line holds the refusal
  text, and the new case passes alone (`bb-new-case.log`). Main's battery and the capability-simulation matrix on
  the same host (`bbx-test.sh`, `bbx-main.log`, `bbx-guard.log`): 35 of 45 suites fail the same cases under both
  builds. In the other ten, "split-p2 dynamic fold matches the composed route per profile" fails under one build
  or the other on nine simulation profiles, and "fused trio override plans the rope pair with the gemv route off"
  failed once under the guard (`bb-omarchy_fused_chain_tests.log`). Run 20 times under each build
  (`bbf-test.sh`, `bbf-test.log`), that case failed 3 times under main and never under the guard: both cases are
  flaky on main.
- Three models on the 13-inch M1 (`bb_models.py`: an 8192-token prefill and 16 greedy tokens each; the guard in
  `eg-mod3.log` and `bb-models.log`, main in `bbm-models2.log` and `bbm-out.log`): Qwen3-4B-Instruct-2507-4bit,
  Llama-3.2-3B-Instruct-4bit and Qwen3.5-4B-MLX-4bit run with no refusal, and each returns the same 16 tokens under
  both builds.
- Inkling-2-Mini decode on the 16-inch M1 Max, main against the guard in the order m,h,h,m (`eg-perf.sh`,
  `eg-i-*.log`; `decode_steady.py` is in `receipts/2026-12-10-g13c-word-r2s4/`, `check_digests.py` in
  `receipts/2026-12-09-inkling-depth-attention-load-hoist/`): median 18.575 ms per token for main and 18.602 for
  the guard (1.0014). The guard's second run ended at 97.9 C. Each prompt produced one token digest across all runs.
