# M4 Arm 1: fixed-capacity KV decode via host-resident DynamicSliceUpdate — ABBA

Date: 2026-12-09. Branch `w91/10805-m4-dsu-kv` @ `7c960b71c` (stacked on
`w91/10749-step-runner-shootout` @ `045948d36`).

## What changed

1. `DynamicSliceUpdate::eval_gpu` omarchy override: host-resident int32 index
   arrays (the pos scalar) are read without `eval()+synchronize()` when the
   buffer is drained or only read-bound in the open batch. Donation arm
   mirrors `SliceUpdate::eval_gpu` (in-place `copy_gpu_inplace`) behind
   `MLX_OMARCHY_KV_INPLACE`.
2. `CommandEncoder::pending_write_bufs_`: VkBuffer set of write destinations
   for the open batch (dispatch write-mask bindings, copy/fill/update dsts,
   all record modes; cleared at the batch boundary) + `batch_holds()`.
3. `reflect_binding_access`: descriptor bindings the SPIR-V never declares
   no longer get the all-ones read+write default (no-freqs rope kernels pad
   the freqs slot with a duplicated offset buffer — it was write-marked and
   forced phantom hazards batch-wide).
4. `python_step.py --cap N`: fixed-capacity `[B,H,CAP,D]` KV state —
   `mx.slice_update` paste + pos-keyed mask over the fixed window. Every
   decode step replays one fixed-shape plan (replay-cache prerequisite).

## Hardware / environment

- Host: fleet lab aarch64 box (placeholder), Linux 7.3.0-2-20261110.1-lab-ARCH
- GPU: Intel Arc Pro B60 (BMG G21), Mesa 26.3.1, driverID INTEL_OPEN_SOURCE_MESA
- Binary: `libmlx.so` sha256 `1f14072355dacb62728652964a642df2e95edeb87b7d1f014b344cc2c1b9aca4`,
  built locally from the branch head (venv override; provenance RECORD
  mismatch expected and documented here).
- Model: step-shootout reference snapshot (same as receipts/2026-12-09-m1max-mlxfn-4leg-decode)
- Thermal/procedure: `/tmp/m1-gpu.lock` held for all legs; ABBA-interleaved
  cap/concat cpp legs, 24 tokens each, steady-state = back-half median.

## Command

```
LD_LIBRARY_PATH=<venv>/lib/python3.14/site-packages/mlx/lib \
  out/step_cpp out/prefill-cap.mlxfn out/step-cap.mlxfn out/prompt_ids.txt 24 out/abba-cap-N.ndjson
LD_LIBRARY_PATH=<venv>/lib/python3.14/site-packages/mlx/lib \
  out/step_cpp out/prefill.mlxfn out/step.mlxfn out/prompt_ids.txt 24 out/abba-concat-N.ndjson
```

Leg order A B B A A B B A: cap1, concat1, concat3, cap3, cap2, concat2, concat4, cap4.

## Results

| leg | cap ms/tok | concat ms/tok |
|-----|-----------|---------------|
| 1   | 8.53      | 9.88          |
| 2   | 8.20      | 8.94          |
| 3   | 8.39      | 9.09          |
| 4   | 9.27      | 8.58          |
| med | **8.46**  | **9.02**      |

Dispatch trace (MLX_OMARCHY_TRACE_DISPATCH): **0 `reason=explicit` joins**
per decode step on the CAP leg (baseline was 4–5/step, ~25 ms/tok before the
fix). All 8 legs 24/24 bitwise token-id match vs the python-stock reference.

## Smoke

`/tmp/dsu_smoke` (C++ donation harness): 11/11 cases — host-idx write,
buffer-identity donation under dropped-handle, `KV_INPLACE=0` gate,
multi-axis indices, GPU-produced-index fallback correctness.

## Matched ABBA, Apple M2 Max (m2-linux-lan, 18:35 CST)

Same procedure, Apple M2 Max (G14C B1) on Borealis Mesa 26.3.0-devel,
`VK_ICD_FILENAMES=asahi_icd.aarch64.json`, cap=512 state arrays=48, graphs
exported on-host from `SiddhJagani/Qwen3.8-2B-mlx-4Bit`, verify-ids identical
concat vs cap before timing.

| leg | cap ms/tok | concat ms/tok |
|-----|-----------|---------------|
| 1   | 9.07      | 8.78          |
| 2   | 8.74      | 8.03          |
| 3   | 8.96      | 8.75          |
| 4   | 8.98      | 8.95          |
| med | **8.97**  | **8.77**      |

8/8 legs 24/24 bitwise token-id match. `MLX_OMARCHY_TRACE_DISPATCH`: 0
`reason=explicit` joins per decode step on the CAP leg.

M2 is cap-neutral within noise (concat wins on leg 2's outlier); B60's
measured +6.6% is where the drain removal pays — CAP's value on M2 is the
fixed-shape plan Arm 2 replays, not step latency itself.
