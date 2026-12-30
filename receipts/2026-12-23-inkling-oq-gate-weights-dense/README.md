# Inkling oQ loader: dense message-gate weights, +11.5% decode on M1 Max

`mlx-community/Inkling-2-Mini-oQ4e-mtp` packs both up-projection weights of a message gate into
one `loop_gain_forget` tensor. The loader split it with `gain_forget[i][:, :hidden].T`, which is a
transposed view. `InklingMessageGatePost::eval_gpu` needs row-contiguous weights, so it copied both
2304 x 64 float32 matrices into temporaries on every call. The loader now stores them
row-contiguous once.

## Profile

Decode only, 54 tokens, diagnostics wheel, same prompt. Full tables: `decode-profile-before.txt`,
`decode-profile-after.txt`.

| per token | main | branch |
|---|---|---|
| `CopyGeneralF32` dispatches | 165.3 | 0 |
| `CopyGeneralF32` GPU time | 2.79 ms | 0 |
| all dispatches | 1200 | 1022 |
| submissions | 6.02 | 3.41 |
| summed dispatch time | 25.79 ms | 22.80 ms |

These 96 weights (56.6 MB) were the only parameters of the loaded model that were not
row-contiguous.

## Decode speed

581-token prompt, 128 greedy tokens. Samples: `results.json`.

| test | main | branch | change |
|---|---|---|---|
| one process, layout switched between runs, 6 runs per arm | 44.58 tok/s | 49.71 tok/s | +11.5% |
| fresh process per arm, main-branch-branch-main, 2 runs each | 44.49 tok/s | 49.52 tok/s | +11.3% |

Values are medians. The slowest branch run (49.50 tok/s) is faster than the fastest main run
(44.73 tok/s). Median prefill is 3.30 s and 3.27 s in the one-process test.

## Parity

- All 20 timed runs give the same 128 token ids (`e438381dca86aa14`).
- The float32 bytes of the full log-probability rows over 64 tokens have the same SHA-256 in both
  arms (`0412d28e76dc9c75`).
- `mx.array_equal` holds for all 96 weight pairs.

## Setup

- Source commit of the wheel: `1e0d29b1c`. Both arms use wheel `0.33.0.dev202612231014+1e0d29b`,
  `libmlx.so` SHA-256 `ef51ef817f7d...`. The arms differ only in the loader,
  `mlx_lm/models/inkling2/checkpoint.py`: main `d5f31ec72e0a...`, branch `653161681827...`. The
  committed loader is `6159042927db...`; it differs from the measured one in one docstring.
- Profile wheel: `0.33.0.dev202612210818+diag.ffd7bc5` for both tables.
- mlx-lm 0.31.3 with this repository's patch series.
- Apple M1 Max (G13C C0), system firmware 26.6.2, kernel `7.3.0-6-2-egpu-ARCH`, Mesa
  26.3.0-devel Honeykrisp.
- Model revision `3eea042751cd296b7266628a8342c1749242e1fe`, 4-bit affine group 64 with 98
  per-layer overrides (NVFP4 experts). `config.json` SHA-256 `748bb4b83536...`,
  `model.safetensors.index.json` `b4004624596e...`.

## Commands

```sh
python weight_layout_ab.py "$MODEL" 128 3      # one process
python loader_abba.py "$MODEL" 128 2           # once per fresh process, loader file swapped between
MLX_OMARCHY_GPU_PROFILE=out.jsonl python scripts/profile_generate.py --model "$MODEL" \
  --raw-prompt --prompt "$PROMPT" --max-tokens 64 --markers out.markers
python decode_table.py out.jsonl out.markers
```

## Timing, thermal and device state

The job held the machine's GPU queue slot. No other process used the GPU during the job. Arms
alternate so that heat affects both equally, and each arm's spread is under 1%. Kernel GPU timeouts:
0 before and 0 after. Six processes in a row opened the Vulkan device and completed.
