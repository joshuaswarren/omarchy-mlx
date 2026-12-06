# M1 Max (G13C): Inkling-2-Mini fold-plan cache key, and where decode time goes

## Summary

Two results from one audit of the Inkling-2-Mini decode path on an M1 Max:

1. The fold-plan cache missed on every decode step. `fast::InklingRelLogitsMask`
   outputs `[1, H, 1, keys]` carry the key length in their shape and the key
   hashed it verbatim, so every token past the longest earlier generation
   replanned the whole tape. Masking that axis (the same `len > 0` mask the KV
   slice already gets) makes steady-state decode hit: plan 3.6-3.9 ms per step
   before, about 1.0 ms after. Generated ids are identical.
2. Decode on this chip is GPU-bound, not host-bound: GPU busy 97.1 percent
   across the 96-token window, 3 submissions per step of 7.2 ms mean GPU time
   each, 0.19 ms median gap between submissions. The host saving therefore
   does not move tok/s here (ABBA parity). It removes CPU work per token and
   matters where the GPU is faster relative to the host.

## Hardware and environment

- Apple M1 Max (G13C C0), kernel `7.3.0-2-20261110.1-lab-ARCH`, system
  Borealis ICD (`asahi_icd.aarch64.json`).
- Model: `mlx-community/Inkling-2-Mini-4bit`, HF revision
  `9c0e2960609ba7cb40daf92c6f7bf8ed56e1dd62`, loaded with the quant map of
  `receipts/2026-12-05-g13c-moe-decode-budget-60000` (affine g64; nvfp4 g16 +
  global_scale for experts of layers 0-19). `config.json` sha256
  `df541505558c5dcc6b1268129b015a016850a42cda7bfb8739ec58420df9238f`.
- mlx-lm 0.32.0 with this repository's patch series applied
  (`scripts/apply-mlx-lm-patches.sh`). `MLX_DISABLE_COMPILE=1`,
  `HK_SYSMEM=28000000000`, no other overrides.

### Host conditions (why this is not a quiescent host)

The M1 Max is a shared lab host. During every run two other lanes' jobs
were resident: a `llama-server` at about 96 percent of one CPU core and an
`ane-run` at about 55 percent of one core (10 cores; `ps` snapshot per run
in `provenance-per-run.txt`, process names and CPU percent only). Neither
holds the GPU: `llama-server` had no DRM file descriptor open and
`ane-run` holds the ANE device. The GPU itself was exclusive to each
measurement through `flock /tmp/m1-gpu.lock`, and no LiteLLM traffic
reached this host (it serves nothing from this checkout). Stopping another
lane's job is outside this lane's authority (one owner per host), so the
comparison controls for the shared CPU load instead of removing it: the
two arms are interleaved A B B A on the same host within the same 150 s,
each run prints the one-minute load average before and after its timed
window (2.8 to 4.5 across the 16 runs, `abba-results.txt`), and the
decode is GPU-bound at 97 percent busy (below), so a CPU-side competitor
at one to two cores does not reach the measured quantity. The plan-time
numbers (`MLX_OMARCHY_FOLD_TIMING`) are host CPU times and carry the same
caveat; their 3.6x separation is far outside the run-to-run spread.

### Provenance gate

`tokps_ids.py` runs `scripts/mlx_provenance.py`'s `installed_provenance()`
before importing mlx and refuses to print a number unless the loaded
`libmlx.so` and core extension match the installed wheel's RECORD. Every
ABBA run below printed `verified=match` with the arm's own wheel version
and `libmlx.so` sha256 (`provenance-per-run.txt`); the harness commit
stamped in those lines is `d2efe9dfe` (clean tree).

## Builds

| arm | commit | wheel version | libmlx.so sha256 |
|---|---|---|---|
| parent | `5b4024916` (main) | `0.32.4.dev202612061835+5b4024916` | `62d88a5f26a7fd3731aeac8574d66fd37ccb54e58e5de79c9b10cae6640eb87d` |
| changed | `d2efe9dfe` (this branch) | `0.32.4.dev202612061907+d2efe9dfe` | `dd3491d2ab89fa59512a2cb2203797474c5a22cc63e892076de17cc47ef1bdc4` |

The stamps equal the commits each arm was meant to be, and they differ.

## Commands

Harness: `tokps_ids.py` (below), provenance gate first, then 8 warm-up
tokens, then 96 timed tokens, prompt "The capital of France is", greedy;
prints tok/s over the 96 tokens, the sha256 of the generated ids and the
load average around the timed window. Each run holds `flock /tmp/m1-gpu.lock`.
`MLX_OMARCHY_SCRIPTS` points the harness at the repo's `scripts/` dir.

```
MLX_OMARCHY_FOLD_TIMING=1 python tokps_ids.py <model-dir> 40      # cache status per step
python tokps_ids.py <model-dir> 96                               # ABBA arm
MLX_OMARCHY_GPU_PROFILE=prof.ndjson MLX_OMARCHY_GPU_PROFILE_DISPATCH=0 \
  python tokps_ids.py <model-dir> 96                             # buffer-mode GPU busy (diag wheel)
```

## Results

### Fold-plan cache (`MLX_OMARCHY_FOLD_TIMING=1`, 40 tokens, tape 2954 nodes)

| arm | steady decode steps | plan time per step |
|---|---|---|
| parent | `cache=miss` on every step | 3584-3965 us |
| changed | `cache=hit` on 47 of 52 (the 5 misses are the prefill and warm tapes) | 967-1112 us |

Fold counts are identical on both arms at every step (`gemv=16 ... prologues=1
slice-pairs=48`).

### Distinct-build ABBA, 4 rounds A B B A, 96 tokens, provenance verified per run

| arm | r1 | r2 | r3 | r4 | median |
|---|---|---|---|---|---|
| parent | 41.97, 41.47 | 42.26, 42.26 | 42.13, 41.99 | 40.90, 41.21 | 41.98 |
| changed | 42.08, 42.06 | 42.26, 42.10 | 42.14, 41.78 | 41.05, 40.90 | 42.07 |

All 16 runs: `ids_sha256=3aa12221a7f107e7`, `verified=match`. Parity in
tok/s (0.2 percent, inside the 1.4 tok/s round-to-round spread);
token-identical. An earlier pass without the provenance gate gave the
same picture (41.15 vs 40.96, same ids) and is superseded by this one.

### Where the step goes (parent build, per decode step, medians over 96 steps)

Host (`MLX_OMARCHY_STEP_TIMELINE`, release wheel): wall between eval calls
22.13 ms; 2962 tape nodes; `scope_plan` 3.43 ms; `fusion_check` 4.35 ms;
`prim_eval_gpu` 2.91 ms; 1201 dispatches; 3 `vkQueueSubmit` (0.11 ms total);
descriptor writes 0.31 ms.

GPU (`MLX_OMARCHY_GPU_PROFILE_DISPATCH=0`, diag wheel at `d2efe9d`, last
288 submissions = 96 steps): span 2145.9 ms, busy 2083.2 ms, **busy fraction
0.971**; per-submission GPU time p50 7.82 ms, mean 7.23 ms; inter-submission
gaps p50 0.194 ms, p90 0.217 ms, total 62.7 ms (2.9 percent of the span).

So one step costs about 22 ms of GPU time for 1201 dispatches, about 18 us
per dispatch on average, while the host records the next step underneath
(`MAX_ACTIVE_TASKS` throttles it to the GPU). The submit path is 3 percent;
the host plan and matcher work is hidden; dispatch count times per-dispatch
cost is the term that sets Inkling decode speed on G13C.

## Files

- `tokps_ids.py`: the harness (provenance gate + timed decode + id digest).
- `abba-results.txt`: the 16 ABBA lines as printed, with load averages.
- `provenance-per-run.txt`: per-run provenance line, load average and the
  other CPU consumers at run start.
- `buffer-busy.txt`: the busy-fraction computation output.
