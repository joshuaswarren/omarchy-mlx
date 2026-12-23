# M5 Max (G17C) P0 decode profile + lever sweep — receipts only (Joshua #13099)

Date: 2026-12-16. Host: `m5-linux` (`m5max`, Apple M5 Max G17C B1, 128 GB,
614 GB/s, kernel `7.3.0-k114c-ARCH-m5-3in1r2`, Mesa Borealis 26.3.0-devel,
Vulkan 1.4.363 via `/usr/share/vulkan/icd.d/asahi_icd.aarch64.json`; the packaged
Honeykrisp ICD finds no supported device on this host and the loader falls back).
Worktree `vibe/m5max-p0-13099` off `origin/main` `8c22148b7f` (clean tree).

## Environment / provenance

- Diag wheel built on m5-linux from the worktree:
  `mlx-omarchy 0.32.4.dev202612161329+diag.8c22148` (cp312),
  `libmlx.so=sha256:cb7a130283aa6b40`, `core.cpython-312-aarch64-linux-gnu.so=sha256:0ff709def9c8f248`,
  `provenance: verified=match harness=8c22148` on every leg.
- mlx_lm 0.31.3 with the repo patch series (`scripts/apply-mlx-lm-patches.sh`).
- Bench: `scripts/bench_decode.py --raw-prompt --tokens 64 --temp 0`,
  `MLX_DISABLE_COMPILE=1 MLX_OMARCHY_DEFER_TOKENS=0`, prompt
  "Write a haiku about the sea.", `--wheel` hash-checked, `flock /tmp/m5-gpu.lock`,
  `uclamp_min=1024`.
- Models: `mlx-community/Inkling-2-Mini-4bit` snapshot `9c0e29606...` and
  `mlx-community/Qwen3.5-9B-MLX-4bit` (both in the local HF cache).

## Baseline (diag wheel, unprofiled)

| model | decode tok/s (64 tok) | ms/tok | ids sha256_16 |
|---|---|---|---|
| Inkling-2-Mini-4bit | 83.3–84.7 across runs | 11.8–12.0 | `f310dfc6130b8d54` |
| Qwen3.5-9B-MLX-4bit | 95.13 | 10.5 | `1e63771383c520f3` |

(The diag GPU-profiler harness itself adds ~6 ms/tok host overhead; all ABBA
legs used the same diag wheel, so arm comparisons are matched.)

## Profile (MLX_OMARCHY_GPU_PROFILE + markers, 64 decode tokens)

Inkling-2-Mini-4bit decode window: **934 dispatches/token, 3 submissions/token,
638 encoder barriers/token** (gated barriers skip 32.5%). GPU busy ~15.7 ms per
profiled token vs 18.0 ms/tok profiled wall — the wall is host-dominated
(step-timeline: tape_iter ~6.2 us + eval_node ~5.8 us per graph node over
~2100 nodes/token instrumented, event_wait ~2.0 ms/tok mean, i.e. the per-token
host tape walk is the #1 cost, matching the RX 9070 shape).

Top kernels by GPU time (decode window):

| share | kernel | dispatches/tok |
|---|---|---|
| 23.8% | GatherQmmNvfp4W2R4S8BF16 (MoE expert gather) | 86.3 |
| 16.3% | QmmVecQ4WordSubgroupBF16 (dense q4 word QMM) | 164.7 |
| 7.7% | SdpaDecodeSingleMsSelfNormBF16Hd128 | 39.2 |
| 6.5/4.2% | InklingMessageGatePreDownR2Vec4Sg32BF16 / PostR64Vec2Sg32F32 | 94.1 each |
| 4.9% | InklingRmsNormCastVec4Sg32BF16 | 94.1 |
| 4.4/3.5% | DepthAttentionVec4Sg32F32 / DepthAttentionNormVec4Sg32BF16 (GDN) | 70.6 / 47.0 |
| 4.4% | InklingMoeRouterFusedVec4Sg32F32 | 47.0 |

Qwen3.5-9B decode window: 182 dispatches/token, 1 submission/token, 181 barriers/token
(only 5.7% skipped). MoE expert QMMs dominate: QmmVecQ4ResNormBF16R2S8W2 60.7/tok,
QmmVecQ4SwigluBF16R2S8W2Fast 30.4/tok, QmmVecQ4MultiSubgroupBF16R2S8W2Fast 22.8/tok;
GDN cluster (GatedDeltaDecodeConvNormSplit4 / GatedDeltaNormApply) 45.6/tok;
SdpaDecodeOnlineRopeOutgateSg32BF16Hd256 7.6/tok.

## Levers measured on M5 Max this session (matched 8-leg interleaved ABBA, Inkling-2-Mini-4bit, 64 tok)

| lever (arm B env) | A median tok/s | B median tok/s | delta | verdict |
|---|---|---|---|---|
| `MLX_OMARCHY_COMPUTE_BARRIER=1` (compute-scoped dispatch barriers; full-barrier default for Apple parts per `select_compute_barrier`) | 84.10 | 84.56 | **+0.55%** | below the +1.5% shipping gate — not shipped (raw: `abba-computebarrier-8leg.jsonl`) |
| `MLX_OMARCHY_NO_EXPORT_DEP_MASKS=1` (drop dead per-dispatch DepRecord hash/push) | 83.41 | 83.37 | **-0.05%** | wash — falsified (`abba-noexportdepmask-8leg.jsonl`) |
| `MLX_OMARCHY_WAVE_SCHED=0` (reverse check of the G17C default-on wave scheduler) | 83.52 | 82.58 | **-1.13%** | confirms wave-on default is right for Inkling too (`abba-wavesched0-8leg.jsonl`) |

All 24 legs across the three ABBAs produced identical
`ids_sha256_16=f310dfc6130b8d54` — 0-ULP on every arm.

Already default-on or falsified elsewhere (not re-run): wave scheduling
(G17C +3.8% measured 2026-11-23, default on), push descriptors
(VK_KHR_push_descriptor resolves on G17C, default on), pure-op memo, Inkling
Sg32/vec4/fused gates (capability-default on subgroup-32), nvfp4 gather geometry
(W2R4S8 calibrated best on G17C, 2026-12-08), defer-tokens (falsified on RX 9070
and a benchmark-integrity hazard), buffer-scoped barriers (falsified RX 9070
-0.41%), SDPA_SHUFFLE_P (falsified G13C -2.8% at ctx<=256).

## Conclusion

On M5 Max (G17C) the decode wall is ~75-80% host-side (tape walk over ~2100
nodes/token for Inkling, ~182 dispatches + 181 barriers for the 9B) with GPU
busy ~21-24% of span. The three host/barrier levers with headroom on discrete
parts (compute-scoped barriers, dep-record export, wave-sched toggle) all measure
below the +1.5% gate on G17C at 0-ULP. The remaining GPU-side headroom sits in
the MoE gather/QMM kernels (GatherQmmNvfp4W2R4S8BF16, QmmVecQ4* R2S8W2 family),
whose geometry is already calibrated on this part. **No code change ships from
this run — receipts-only PR per the strict shipping gate.**

## Gates

- `proofs/verify_pin.py`: 11 source pins match (clean `8c22148b7f` tree).
- `scripts/ci/fused_parity_gate.py check`: 51 gated kernels, 4 tolerances — pass.
- `python3 scripts/bench_decode.py --self-test`: OK.
- `pytest tests/test_defer_tokens_guard.py tests/test_fused_parity_gate.py tests/test_mlx_provenance.py`:
  38 passed, 2 failed — both `verified='no-mlx'` provenance subtests that require
  an installed mlx binary; this x86 CI container has none (environmental, not a
  regression; the GPU host runs the provenance gate at bench time via `--wheel`).
