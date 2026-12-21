# 2026-12-21 — GPU+ANE overlap benchmark + island-B ordering fix (Parakeet encoder, jwm1)

Host: jwm1, 13-inch MacBook Pro M1 (Apple T8103, `apple,j293`),
kernel `7.3.0-6-1-ARCH`, ANE `apple,t8103-ane`.
Wheel: `mlx-omarchy 0.32.4.dev202612181529+850e994a`.
Bundles: `parakeet-1` island set (`island-attn-a-kt`, `island-pv`,
`island-select-8head`, `parakeet-encoder-whole`), libane-strict
`afaf5c88`, resident-batch session, `MLX_OMARCHY_WHOLE_ENCODER=0`.
Workload: one 30 s Parakeet encoder pass per timed iteration, pinned
encoder source `b650695c…`, `nice -n 10`, GPU+ANE locks held.

## What changed

- `overlay/tools/coreml/bench_ane_overlap.py` (new): encoder-pass
  benchmark that decomposes wall into island marshal / exec / pack-back,
  samples `agx_stats`/`ane_stats` `busy_ns` for per-engine busy and
  GPU∩ANE overlap share, runs interleaved placement arms in one process
  (`--arms AC,GPU,AC,GPU`), and records `hidden_sha256` per pass as the
  parity record.
- `overlay/tools/coreml/vulkan_encoder.py`: island B (the −inf
  attention-mask select) no longer rides island A's submit. Its `b`
  operand `matrix_bd_*` is the rel-pos bias chain
  (pad→reshape→slice→mul) rooted at A's `attention_scores_*` output, so
  B can only marshal after A completes. The old ride-along made every
  `MLX_OMARCHY_PLACED` containing `B` die with
  `EncoderRunError: unresolved tensor 'attention_scores_1_cast_fp16'`
  (verified on this pin). B now submits at its own statement via
  `_run_island_b`, once the bias chain has materialized.

## Measured (ABBA, medians of 3 measured passes per arm)

| arm | wall ms | gpu_busy s | ane_busy s | overlap | hidden sha |
|---|---|---|---|---|---|
| AC  | ~2167 | 1.46 | 0.016 | ~0.001 | `e2444476` |
| ACO | ~2150 | 1.46 | 0.016 | ~0.001 | `e2444476` |
| GPU | ~1814 | 1.80 | 0 | 0 | `598c39a9` |

Whole-encoder bundle arm: ~2150–2250 ms, same decomposition.

## Findings

1. **The island dependency chain is strictly serial.** Per layer:
   A (rel-pos + content scores) → GPU bias/softmax chain → C (PV
   matmul) → GPU → next layer. B also depends on A (see above). There
   is no data-independent GPU work inside a pass to overlap ANE exec
   against, so `overlap_frac` ≈ 0 on every arm — the engines never share
   the window. Cross-chunk overlap already exists one level up
   (`parakeet_dictation` prefetches the next chunk's encoder on a worker
   thread while the decoder runs).
2. **exec_ns is staging-bound, not compute-bound.** ~320 ms/pass of
   island exec against ~16 ms of measured ANE `busy_ns`: >95% of the
   round time is host staging (socket payload transport + worker
   BO pack/unpack), not device work.
3. **marshal_ns ≈ GPU input readiness.** ~1.5 s/pass is `mx.eval`
   waiting for the GPU to produce island inputs; it tracks `gpu_busy_s`
   almost exactly.
4. **Net: the AC/ACO island arms are ~19% slower than all-Vulkan on
   this host** (2167 vs 1814 ms). The matmuls leave the GPU
   (gpu_busy 1.80 → 1.46 s) but the staging+crossover cost exceeds what
   they save. This matches the documented disposition that only ABC was
   ever a measured win — and B currently cannot run at all (below).
5. **`island-select-8head` fails at `ane_exec` on this runtime.** After
   the ordering fix, a standalone `--serve` submit with synthetic
   inputs fails inside `ane_exec` in ~4 ms — a device-level rejection
   of the `apple-parity-boolean` program, not an input problem. The
   bundle likely needs re-minting against the current libane-strict /
   driver; until then `B` placement is unavailable.
   `select` is in the parity harness's value-exact op class, so a
   working B bundle would be bit-exact vs the GPU select.

## Bit-parity

- AC and ACO produce identical `encoder_hidden` sha256
  (`e2444476e949e3f4`) across all measured passes and across fresh
  sessions — the ANE path is deterministic.
- The all-GPU arm differs (`598c39a9484fa7ba`) by construction: the
  matmuls run different kernels. ANE-vs-GPU parity is governed by the
  encoder parity harness's relative-L2 contract, not bit equality.
- ABC could not be parity-checked: the B bundle fails `ane_exec` before
  producing output (finding 5).

## Next steps (not in this PR)

- Re-mint `island-select-8head` for the current libane-strict ABI, or
  drop B from the placement docs until it passes a standalone exec.
- The crossover cost is dominated by socket payload transport
  (~344 MB/pass) and worker BO staging. Shared host staging buffers
  (memfd, per the AGENTS.md contract) are the clean-room path that
  could pull exec_ns below the GPU matmul time it displaces; file-based
  payloads were already measured slower (worker `read_file` cost
  14–19 ms per 3 MB input, per `ane_resident.py`).

## Reproduce

```sh
MLX_OMARCHY_WHOLE_ENCODER=0 python3 overlay/tools/coreml/bench_ane_overlap.py \
  --source <encoder-source/b650695c…> --capture <parakeet reference dir> \
  --bundles /usr/share/mlx-omarchy/parakeet-1/bundles \
  --worker <venv>/lib/python3.14/site-packages/mlx/bin/mlx-omarchy-ane-worker \
  --libane /usr/share/mlx-omarchy/parakeet-1/libane/libane-strict.so \
  --pin /usr/share/mlx-omarchy/parakeet-1/parakeet-runtime-pin.json \
  --arms AC,GPU,AC,GPU --passes 3 --warmup 1 --out overlap.json
```
