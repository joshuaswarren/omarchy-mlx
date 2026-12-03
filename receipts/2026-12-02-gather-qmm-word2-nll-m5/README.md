# gather_qmm 2-bit word route: teacher-forced NLL A/B on the M5 Max (G17C)

This run decides whether `MLX_OMARCHY_GATHER_QMM_WORD2` (2-bit bf16 `gather_qmm` decode on the word-per-lane kernel,
`GatherQmmWord2BF16`) can be on by default. It uses the machine, wheel, model, text, method and tools of
`receipts/2026-12-02-gather-qmm-word4-nll-m5/`. Read that README for the hashes and the method. The scripts are in its
`tools/`, and the `nll_pair.py` there is the exact file this run used (sha256 prefix `208f126d8e0d8a12`, logged in
`out/run.log`).

## What differs from the 4-bit run

- `--requant-experts 2:64`: at load, `nll_pair.py` re-quantizes all 120 `QuantizedSwitchLinear` modules of
  `mlx-community/Qwen3.5-35B-A3B-4bit` to 2-bit group 64, so every routed-expert `gather_qmm` call is 2-bit. Both
  arms use the same re-quantized weights. The absolute NLL is higher than the 4-bit model's. The test is the
  paired route difference on identical weights.
- Arms: D2 default (the element kernels), W2 `MLX_OMARCHY_GATHER_QMM_WORD2=1`.
- Command: `ARMS="D2 W2" bash tools/run-word-nll.sh <unpacked wheel tree> <outdir>`, with the word4 receipt's `tools/`.

## Results (`out/`, 2026-12-03 01:44 to 02:18 UTC)

| Arm | Mean NLL | top1 digest | Decode step median |
|---|---|---|---|
| D2 default | 1.63345 | 7c8b77edb79629f7 | 77.66 ms |
| W2 WORD2=1 | 1.63566 | d2fc123b2a1c4804 | 58.03 ms |

- W2 minus D2: paired mean +0.00221, cluster SE 0.00312, interval [-0.00403, +0.00845], bound +-0.02: **ACCEPT**.
  3069 of 3072 positions differ, so the route did change. The argmax differs at 112 of 3072 positions.
- The whole-model decode step went from 77.66 ms to 58.03 ms.

Only group 64 ran here. The gate also takes group 128 through the same kernel; the device test
`gather_qmm bf16 2-bit decode is default-on and within 1.5 bf16 steps of fp64` covers both group sizes.

## Files

`out/`: `run.log`, and each arm's `.out`, `.err` and `.npz` (per-position NLL, which `nll_cmp.py` reads). In
`run.log` the home directory prefix is shortened to `~/`.
