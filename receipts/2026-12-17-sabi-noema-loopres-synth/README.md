# Sabi Noema-1.5 LoopRes (R=2) — synthetic parity receipt (wG5)

Date: 2026-12-17. Host: opencode-go dev container, mlx-cpu 0.32.4 (omarchy
build), load average 130-170 during the run (timing numbers were NOT
taken; this is a correctness receipt only).

## What was implemented (this branch)

- `scripts/vendor/mlx_lm_qwen35_loopres/loopres.py` — the driver: loads
  `loopres_adapter/{adapter_config.json,adapter.safetensors}` from a model
  directory (sabicap/sabi-noema-1.5 layout, no weights downloaded — the
  24 MB adapter is synthetic for tests, the real one verified by shape
  inventory from HF range reads), validates geometry (A_FULL state/kv
  policy, superblock granularity, loop-region alignment to
  `full_attention_interval`, all 23 tensor shapes) and replays the core
  `loop_start..loop_end` for `num_loops` passes:
  - prelude layers once on the model's own caches;
  - pass 1 unmodified, every super-block output banked (fp32 Gemma-style
    key norm, scale = 1 + weight);
  - passes 2..R: each super-block starts from the FP32 depth-wise router
    (sliding window W=2, prelude anchor, low-rank token query r=128,
    pseudo-query, per-site relative bias), runs the SAME layers against
    SEPARATE per-pass caches (kv_policy a_full — pass-2 KV + GDN state
    slots never touch pass-1), banks its outputs, and an exit route
    feeds the Coda layers.
  - `reset()` drops the per-pass state; a COMMIT/RESET trim must recompute
    pass 2 from the trimmed position (reading stale pass-2 state would be
    the one way to corrupt tokens).
- `scripts/patch-mlx-lm-qwen35-loopres.py` — installs the driver as
  `mlx_lm/models/qwen35_loopres.py` and hooks `qwen3_5.py` (looped forward
  replaces stock only when a driver is attached) + `utils.py` load path
  (attachment on a bundled adapter; `MLX_OMARCHY_LOOPRES` pass-count
  override, `1` disables; `MLX_OMARCHY_NO_LOOPRES=1` skips). Idempotent;
  drifted anchors leave the venv stock. Chains after the qwen4-loop
  utils block. Wired into `apply-mlx-lm-patches.sh` (both series).

## Evidence (summary.json)

- Router parity: driver `route()` vs a NumPy transcription of the upstream
  vLLM plugin (`vllm_loopres/loopres_router.py`) — max |diff| =
  2.53e-06 (fp32, sites first/mid/exit; softmax reduction order differs
  between mx and numpy — this is allclose-class, not bit-claim).
- Source tables: (pass, site) key/key-id/rel-id lists match the upstream
  `_compute_static_sources` exactly (prelude anchor, window, exit site).
- Two-pass forward: pass-2 owns separate cache objects; after a prompt the
  pass-2 GDN state differs from pass-1; a fresh session replays the same
  12-token greedy sequence bit-exactly (ids in summary.json,
  sha256-16 c9b5bc1c2f943328); pass-2 KV offsets advance in lockstep with
  pass-1 on loop-region full-attention layers.
- Loader wiring: patcher lands on a fixture site tree, is idempotent, and
  leaves drifted files stock (4 tests).
- Adapter refusals: wrong kv_policy, wrong tensor shapes, misaligned loop
  region all raise (3 tests).
- Battery: `python3 -m pytest tests/test_mlx_lm_qwen35_loopres.py -q` —
  12 passed.

## Not claimed

- No full-model numeric parity against upstream torch/vLLM (no torch on
  this box; the synthetic tiny model is fp32 with CPU shims for
  `mx.fast.{rms_norm,rope,scaled_dot_product_attention}` documented in the
  test module — on Metal/GPU hosts the real kernels run).
- No real-weights load test: the BF16 checkpoint is 54 GB and the smallest
  GGUF still dwarfs a synthetic check; the real-adapter shape contract is
  verified from the HF safetensors header (24 tensors — 23 weights plus
  metadata — matching `ServingLoopResRouter` exactly: k_loop [25,5120],
  rel_bias [9,8,25], w_pseudo [2,9,5120], A_q/B_q ×9 sites r=128).
- No speedup claim. LoopRes R=2 is a different (stronger) network, not a
  lossless acceleration; the lossless contract kept here is pass-1-only ==
  stock, per-pass isolation, and trim-safe recompute.
