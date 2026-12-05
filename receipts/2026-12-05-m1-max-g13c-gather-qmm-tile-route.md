# gather_qmm sorted-expert affine tile route vs per-row route (M1 Max)

Source commit: `3c2e6c311c69e42cfdd66b5c50af64ac2d370b0a` (change under test: default `use_tile` off; measured by toggling `MLX_OMARCHY_GATHER_QMM_TILE` and `sorted_indices` on the same wheel)

Host: MacBook Pro M1 Max (G13C), Asahi/Borealis Vulkan ICD
(`asahi_icd.aarch64.json`; packaged Honeykrisp ICD finds no device)
Kernel: `7.3.0-2-20261110.1-lab-ARCH`
Wheel: `mlx_omarchy-0.32.4.dev202612050713+fcbf3c0d6`
(provenance `verified=match`, harness `bench_tile.py`)

## Procedure

`gather_qmm(x, qw, s, b, rhs_indices=rhs, sorted_indices=<flag>,
group_size=64, bits=4, mode="affine", transpose=True)` with
x `[T*topk, 1, K]` bf16 (scale 0.02), sorted rhs over E experts —
the shape mlx-lm SwitchLinear passes in sorted-expert MoE prefill.
Dims mirror Qwen3-30B-A3B: E=128, K=2048, N=768, topk=8, gs64 b4.

- Warmup: 1 correctness eval + 3 timed warm evals per arm.
- Timing: `mx.eval` per call, `time.perf_counter`, **median of 8** timed
  evals (the 6 GB-binding check ran once earlier at T=256 pre-fix and is
  unrelated to this route).
- GPU lock `/tmp/m1-gpu.lock` held for all runs; box otherwise idle,
  no display workload on the GPU, ambient load < 1.
- Interleaved A/B: tile arm (`sorted_indices=True`) and per-row arm
  (`sorted_indices=False`, same sorted rhs data, identical indices)
  measured back-to-back in one process; the env arm
  (`MLX_OMARCHY_GATHER_QMM_TILE=0`, `sorted_indices=True`) measured
  in a second process.

## Results (median of 8)

| rows/expert | index_count | tile route | per-row route | tile / per-row |
|---|---|---|---|---|
| 16 | 2048 (T=256) | 18.38 ms | 5.25 ms | 0.29x |
| 32 | 4096 (T=512) | 24.80 ms | 10.23 ms | 0.41x |
| 64 | 8192 (T=1024) | 37.78 ms | 20.16 ms | 0.53x |

`MLX_OMARCHY_GATHER_QMM_TILE=0` with `sorted_indices=True` at I=2048:
**5.22 ms** — confirms the gate flip recovers the full per-row speed.

## Output equality

Tiled and per-row outputs differ at 328/1572864 elements (0.02%, rel
0.23%) from bf16 accumulation-order reassociation — within the parity
test tolerance; whole-tensor sums match. `env unset` and explicit
`MLX_OMARCHY_GATHER_QMM_TILE=0` dispatch the same per-row kernel and are
bit-identical.

## Note

The gate's `index_count >= 4 * tile_experts` threshold came from
notebook H71, which measured tile winning at 4-8 rows/expert against an
older per-row kernel. The per-row kernels in the current tree are much
faster, so the gate is a pessimization at every measured density. The
route stays available via `MLX_OMARCHY_GATHER_QMM_TILE=1` for re-tuning
on other parts.
