# Qwen4, GDN and FuseSpec shader audit

Base commit: `b020347d0539d2957a96439e49c8c6c08b5ac24f`. Looked for NaN/Inf/denormal faults, odd sequence lengths and shared-memory races.

Three defects are fixed here. Four hazards are listed and not changed. **Nothing in this receipt ran on a GPU.** The runs used lavapipe
(llvmpipe, LLVM 15.0.6, x86_64). CI built `omarchy_fast_ops_tests` and syntax-checked `test_indexer_select.cpp`; the new cases have not been run.

## Fixed

### 1. GDN backward ignores the batch index (`gated_delta_vjp.comp`)

`load_g(t, head)` in both passes and the `h0` read in the save pass had no batch term, so every batch row used row 0's gates and initial state.

Reach is narrow. `fast.cpp` splits `B > 1`, `T > 1` at equal head counts into `B = 1` calls, so ordinary batched training is not affected.
The kernel sees `B > 1` at `T = 1`, and at any `T` with `MLX_OMARCHY_FUSED_VJP_GQA=1`. The existing tests all used `B = 1`.

### 2. GDN backward replay loop has a data race (`gated_delta_vjp.comp`)

Each token overwrote `s_kv` with no barrier after the previous token's reads. The fix adds one barrier per replayed token.
The 2026-10-10 M1 Max receipt shows exact agreement at `B = 1`, `T = 33`, so the race did not show there. On lavapipe it does.

Relative L2 error against a float64 reference, which was itself checked by central differences. `Hk = Hv = 2`. Rows are batch row 0 / row 1.

| Case | Variant | dq | dk | dg | dbeta |
|---|---|---|---|---|---|
| B=1 T=17 | before | 2.4e-02 | 3.0e-03 | 2.3e-02 | 2.5e-03 |
| B=1 T=17 | after | 1.3e-07 | 1.3e-07 | 1.2e-07 | 3.1e-07 |
| B=2 T=1 | before | 1.3e-07 / 1.4e+00 | 1.5e-07 / 9.4e-01 | 2.9e-07 / 5.9e-01 | 1.7e-07 / 3.2e-01 |
| B=2 T=1 | after | 1.3e-07 / 1.3e-07 | 1.5e-07 / 1.2e-07 | 2.9e-07 / 1.9e-07 | 1.7e-07 / 1.7e-07 |
| B=2 T=17 | batch fix only | 4.3e-02 / 3.9e-02 | 4.9e-03 / 3.8e-03 | 6.3e-02 / 3.1e-02 | 5.5e-03 / 1.2e-03 |
| B=2 T=17 | after | 1.3e-07 / 1.3e-07 | 1.3e-07 / 1.3e-07 | 2.4e-07 / 2.4e-07 | 1.8e-07 / 2.4e-07 |

`dv` stays near 1.6e-03 in every correct case because it is stored in bf16. All shapes: `run.log`.

The same file's `bf16_store` also stored Inf as NaN, and stored 65,536 NaN bit patterns as non-NaN (`0x7fffffff` became `0x8000`, which is -0.0).
It now tests for NaN only, like `swiglu.comp` and `binary_simple.comp`. `bf16_check.py` covers every float32 with an all-ones exponent;
no other input can change.

### 3. Indexer kernels drop the tail of large outputs (`indexer_score.comp`, `indexer_expand.comp`)

The host clamps the group count at 65535 and neither shader strided the grid. Scores past 16,776,960 elements were never written.
A 2048-row call over 8192 blocks (32K context at ratio 4) has 16,777,216. The row-layout kernel does not have the problem, but it is opt-in.
`indexer_expand` has the same fault past 67,107,840 tokens. I found no in-tree model that calls `mx.fast.indexer_scores`; it is a public op.

Simulated on lavapipe by dispatching half the groups an output needs (`indexer.log`): before, half the outputs stay unwritten; after, none.
With every group dispatched, before and after are byte-identical.

## Found, not changed

1. **`gated_delta_prefill_coopmat_batch.comp` and `..._coopmat_split.comp`:** in the state-update loop, slice `j + 1` stores `rt_b` with no barrier
   after slice `j` reads it. The batch file's own comment says the store's lane mapping is implementation-defined, so by the spec this is a race.
   The split kernel is on by default for the coopmat route below 512 tokens. Fix: move the wave-closing `subgroupBarrier()` to the end of
   each slice. That is three more subgroup barriers per wave in a tuned kernel, so it needs a speed and parity run on hardware first.
   `..._coopmat_hoist.comp` and `..._coopmat.comp` do not have it.
2. **Inf stored as NaN** in 13 more shaders: 12 GDN prefill and decode files, and `sdpa_vjp_reduce.comp`. Left alone because
   `gated_delta_decode.comp` records that small source changes altered greedy output on G13, so each needs a parity run. Matters only once a value overflows.
3. **NaN gates can be hidden** in the five coopmat prefill kernels: `max(graw, FLT_MIN)` is undefined for NaN in GLSL, so a NaN gate may become full decay.
4. **`gdn_conv_decode.comp` with a one-tap kernel** computes `km1 - 1u` with `km1 = 0` and writes out of range. `GdnConvUpdate::eval_gpu` does not
   reject it. I did not trace whether a caller can request it.

## Checked, no defect found

- Sequence lengths: the chunked prefill kernels bound the last chunk with `min(C, T - t0)` and zero the unused rows. The others loop to `T`.
- Zero and denormal gates: the log-domain kernels floor at `FLT_MIN`, so `g = 0` decays fully with no Inf - Inf. None of the files I searched set float controls,
  so denormal flushing is up to the driver.
- Qwen4 router: sizes not divisible by 4, the tail rows, the NaN ordering key and the cross-workgroup ticket hand-off.
- Gated DeltaProduct at `Dk = 64` writes `sg` out of range for per-key decay, but `fast.cpp` never sends it a 4-D gate.
- FuseSpec: PR #2729 has no shader files, only `solospec.py`, its test and a benchmark tool.

Read in source: 19 `gated_delta_*` / `gdn_*` files, 2 `qwen4_router_*`, 5 `hc_*`, 3 `indexer_*`, `moe_shared_residual.comp` and `sdpa_decode_indexed.comp`.
Not read: `fast_norm_gated.comp` and `lmhead_q2_screen.comp`, which also mention Qwen4.

## Still to run on hardware

- `omarchy_fast_ops_tests`, both `fused gdn vjp` cases. They now include `B = 2` with a different initial state per row.
- `test_indexer_select`, new case `indexer scores write every element past the group-count clamp`, plus the existing row-layout identity case.
- Backward-pass speed: the added barrier runs once per replayed token and its cost is not measured.

## Reproduce

`build.sh` needs `orig.comp` (base commit) and `fixed.comp` (this commit) copies of `gated_delta_vjp.comp` beside it. For the indexer check, build both
versions of each shader to `{score,expand}.{orig,fixed}.spv` with `glslc -O --target-env=vulkan1.3`.

```sh
export VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/lvp_icd.x86_64.json
./build.sh && python3 vjp_check.py . orig nobarrier fixed
python3 indexer_check.py .
python3 bf16_check.py
```
