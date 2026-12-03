# gather_qmm 4-bit word route: teacher-forced NLL A/B on the M5 Max (G17C)

This run decides whether `MLX_OMARCHY_GATHER_QMM_WORD` (4-bit group-64 bf16 `gather_qmm` decode on the word-per-lane
kernel) can be on by default. The earlier gate for this kernel ran on a 14-inch M2 Max with gemma-4-26B-A4B at 1,024
positions and failed its line: word minus element was +0.0248 nats, with an interval of [-0.004, +0.054] that
included zero. This run uses 3,072 positions and a two-sided bound of +-0.02 nats, and it passes.

## Machine, build, model, text

- Apple M5 Max, GPU `Apple M5 Max (G17C B1)`, Mesa 26.3.0-devel d4ad4a4dce, kernel `7.3.0-k114c-ARCH-a3m-daily2`,
  boot id prefix `96aed770`.
- Library: omarchy-mlx `0edf17d35` (PR #1628 with main merged in). Wheel
  `mlx_omarchy-0.32.4.dev202612030030+0edf17d35-cp314-cp314-linux_aarch64.whl`, sha256
  `20634903878c5bcfe9058d01d6fbca2e1fec1187c71f14391f78f8359efaf34c`, libmlx.so sha256 prefix `a5cb51612db8abc9`.
  Python 3.14, mlx-lm 0.32.3.dev30+gde9a97b30. The 4-bit word shader and its gate are the same as on main.
- Model: `mlx-community/Qwen3.5-35B-A3B-4bit` (`qwen3_5_moe`, 256 experts, 8 per token, affine 4-bit group 64,
  bf16). `config.json` sha256 `c0cf317cba802cfb1d2984d4b4afc98ceb3d86450ed757e028383bfb03643964`,
  `model.safetensors.index.json` sha256 `56f02123353b7fe444b287a46a779a836cb939860502908da4a79e3b43931cdb`.
- Text: plain-text extracts of 10 English Wikipedia articles made by `tools/fetch_text.py`, 780223 bytes, sha256
  `9de4a92904ef3d4c5e0ff47cee9558bff07558baa861c32dc4cb5d94d26d6467`, 162158 tokens. The text is not committed;
  `fetch_text.py` fetches it again, and the sha256 shows whether the articles have changed since.

## Method

`tools/nll_pair.py` comes from `receipts/2026-10-19-gdn-bf16a-untiled/tools/`, plus a provenance field and a
`--requant-experts` option that the 4-bit arms do not use. Prefix p in 0..47 is the token window
`ids[o : o + 512]` with `o = p * 577`. The window is prefilled in one call, then 64 teacher-forced decode steps run
at batch 1, one token each. Each step scores the true next token as `nll = logsumexp(logits) - logits[target]`.
48 prefixes x 64 steps = 3072 positions per arm. The route under test is decode (m == 1). Prefill is the same in
every arm.

`tools/nll_cmp.py` computes `d = nll_A - nll_B` per position. The prefix is the unit of replication, and the
interval is the mean of the 48 prefix means +- 2 SE. The verdict is ACCEPT when the whole interval is inside
(-0.02, +0.02).

Arms: D4 default, W4 `MLX_OMARCHY_GATHER_QMM_WORD=1`, D4b default again (determinism check).

Command: `bash tools/run-word-nll.sh <unpacked wheel tree> <outdir>`.

## Results (`out/`, 2026-12-03 01:03 to 01:42 UTC)

| Arm | Mean NLL | top1 digest | Decode step median |
|---|---|---|---|
| D4 default | 0.98364 | 3d941229e17bb98a | 74.64 ms |
| W4 WORD=1 | 0.98026 | 12e4e5804b656a75 | 54.91 ms |
| D4b default | 0.98364 | 3d941229e17bb98a | 74.67 ms |

- W4 minus D4: paired mean -0.00338, cluster SE 0.00270, interval [-0.00878, +0.00202]: **ACCEPT**. 3044 of 3072
  positions differ, so the route did change. The argmax differs at 101 of 3072 positions.
- D4b minus D4: 0 of 3072 positions differ (deterministic).
- The whole-model decode step went from 74.64 ms to 54.91 ms.

The same run also started 2-bit arms (D2, W2). They exited with rc=1 before loading the model, because
`mlx_lm.models.switch_layers` does not exist in this mlx-lm; their `.out` and `.err` files are kept. They do not
bear on the 4-bit result: the 4-bit arms never import that module.

## Files

- `tools/`: the four scripts and `SHA256SUMS-tools.txt`. The committed `nll_pair.py` is the later copy, which
  changes only that one import line (the 4-bit run used the copy with sha256 prefix `0d5b3d1e60a6c633`, logged in
  `out/run.log`). `run-word-nll.sh` reads the scripts from `$HOME/wdn/nll`.
- `out/`: `run.log`, and each arm's `.out` and `.npz` (per-position NLL, which `nll_cmp.py` reads). In `run.log`
  and the `.err` files the home directory prefix is shortened to `~/`.
