# G24: suffix drafting (PromptCopy) + DFlash2 speculative decoding on a standard 8B target (Qwen3-8B BF16)

Date: 2026-12-27. Branch `cez/66d100a4` (commits `15857058b`, `5fd5abd69`, `20f0b38d4`,
`f3c5424a3`, `565ba2350`).

## Hardware and Software Provenance

- Host: `jw16-linux` (ssh alias `16m1mbp`), Apple M1 Max (`apple,t6001`), 64 GB.
- Kernel: `7.3.0-6-2-egpu-ARCH`; boot `c554f3b6-1c8e-4eff-898e-957d4f617029` (up 4 days).
- Packages: `mesa-aurora 1:26.3.0_devel.20261201.234660.a47a8a6766b-1`,
  `vulkan-aurora 1:26.3.0_devel.20261207.236187.ea19aab59df4-3`, `omarchy-mlx 0.7.54rc3-2`,
  `omarchy-mlx-vulkan 0.7.54rc3-1`. Vulkan ICD pinned to
  `/usr/lib/omarchy-mlx/vulkan/honeykrisp_icd.aarch64.json`.
- Python venv (a copy of `~/.local/share/mlx-omarchy/venv` at scratch path
  `~/scratch/g24-venv`): python 3.14.10; `mlx`
  `0.32.4.dev202612091734+w91.deb4f0dc5` (`mlx_omarchy` wheel, GPU device); `mlx_lm 0.31.3`
  pristine wheel plus the `patches/` series from this branch (`apply-mlx-lm-patches.sh`,
  marker `series=patches mlx_lm=0.31.3`); module `models/inkling2/dflash2.py` sha256
  `fd3354aff3e15191...` (the patch's added file at `565ba2350`).
- Models (local Hugging Face cache snapshots):
  - target `mlx-community/Qwen3-8B-bf16` (`85dd0f16bfe491befbc9cf0b4e966664236e5050`, BF16)
  - drafter `RedHatAI/Qwen3-8B-speculator.dflash2`
    (`fccf7e06177d45fc6b5da8d57c341672079ea549`): 5 layers, aux ids
    `[2, 10, 18, 26, 34]`, block size 8, mask 151669, `sample_from_anchor=false`.
- Route pins for verify-row parity (the bench sets them, recorded in the `env` row):
  `MLX_OMARCHY_SDPA_SPLIT_ROWS=1` (as `speculative_generate_step` sets) and
  `MLX_OMARCHY_SDPA_ONLINE=0` (online single-query decode SDPA off, so L=1 decode
  and the L=8 verify pass take the same attention route).

## What changed

`mlx_lm/models/inkling2/dflash2.py` (both twin patches `patches/` and
`patches/mlx-lm-0.32/`, byte-identical) is generalized for standard llama-family
targets (Qwen3-8B and family) and the suffix drafter runs inside the same draft/verify
loop:

1. Target-agnostic lookups: `_target_text_args` (`model.args.text` for Inkling,
   flat `model.args` otherwise), `_target_valid_vocab`, and
   `draft_block` embedding (`getattr(model.model, "language_model", model.model)`).
2. Cache-shape tolerant conv/rewind helpers (`_conv_logical_entries`, guarded
   `_set_conv_capture` / `_rewind_conv_states` / `_rewind_kv_cache`) and
   `make_prompt_cache(model)` (0.31.3 llama/qwen3 `Model` has no `make_cache()`).
3. `_StandardCapture`: in-place pass-through tap capture for targets without a
   `capture=` kwarg (wraps `model.layers` visits `target_layer_ids[:-1]` and the final
   norm for the head input, delegates attributes, restores on exit). Taps are the
   embedding output and per-layer hidden states; the last tap is the head input.
4. Verify pass: full logits every row (`MLX_OMARCHY_FULL_LOGITS=1`, qwen3/qwen3_5
   last-logits trim otherwise returns one row) plus the `MLX_OMARCHY_QMV_SMALL_T`
   preamble, restored after; `MLX_OMARCHY_SDPA_SPLIT_ROWS=1` default.
5. Suffix drafting: `prompt_copy=True` runs `omarchy_maya.PromptCopy` over the
   committed tokens; a `>= 3`-token suffix match proposes the continuation instead of
   the neural block and the drafter observes the skipped context.

`tests/test_dflash2_standard.py`: contract tests (twin patch identity, Qwen3
speculators config normalization, helper resolution) and a toy llama-arch
parity/suffix/capture subprocess test on pristine 0.31.3 and 0.32 series
(`_pristine_venv` + full series apply) that mirrors the qwen3 last-logits trim.

`scripts/qwen3_dflash2_bench.py`: plain greedy M=1 (`stream_generate`, temp 0) vs
DFlash2 neural and DFlash2 + suffix arms at both gate settings, token parity per arm,
row-exact precheck (M=1 x8 vs M=8 argmax), median tok/s, speedup vs plain,
`meets_2x`, and a JSON-lines summary.

## Results

Full run: `--tokens 256 --rounds 3`, 4 prompts, medians over 3 rounds, plain greedy M=1
reference (22.1-22.2 tok/s). `row_exact` precheck (M=1 x8 vs one M=8 forward on the last 8
prompt tokens): greedy argmax diffs **0** on all 4 prompts; bitwise logit diffs
0.82-1.05M of 1,215,488 elements (batched BF16 rounding).

| Prompt | plain tok/s | neural/gate=off | neural/gate=on | suffix/gate=off | suffix/gate=on |
|---|---:|---:|---:|---:|---:|
| `code_algo` | 22.17 | 27.69 (1.249x), drafted 121 | 26.84 (1.211x), drafted 96 | 26.72 (1.205x), drafted 116 | 23.63 (1.066x), drafted 52 |
| `math_chat` | 22.18 | 32.76 (1.477x), drafted 145 | 28.88 (1.302x), drafted 124 | 30.01 (1.353x), drafted 139 | 27.97 (1.261x), drafted 111 |
| `chat` | 22.07 | 25.91 (1.174x), drafted 111 | 25.15 (1.140x), drafted 80 | 26.70 (1.210x), drafted 112 | 25.18 (1.141x), drafted 81 |
| `repeat_code` | 22.17 | 11.68 (0.527x), drafted 122 | 12.01 (0.542x), drafted 58 | 11.97 (0.540x), drafted 121 | 25.21 (1.137x), drafted 80 |

- `meets_2x`: none. Best median speedup **1.477x** (`math_chat`, neural, gate off).
- Drafted fraction of 256 tokens (mean): neural gate off 0.479, suffix gate off 0.479,
  neural gate on 0.336, suffix gate on 0.297.
- Token parity vs plain decode: **1 of 48** arm-runs token-identical; first divergence at
  tokens 10..255 (`repeat_code` 10 on all arms; `math_chat` 48/92/255; `chat` 50/152;
  `code_algo` 70/182/204/247). The loop emits the greedy argmax of the batched verify rows;
  when a verified row's top-1/top-2 sits within the batched-vs-single BF16 rounding drift
  its argmax differs from plain decode's.
- Drift localization (jw16, `diag3/6/7`): the M=8 forward equals the M=1 loop at layers
  0-3 with `MLX_OMARCHY_SDPA_ONLINE=0` (without it layer 0 differs; the single-query online
  decode SDPA kernel rounds differently from the multi-row route — the flag took `row_exact`
  argmax diffs from 2-3 per prompt to 0); layer 4 onward differ by 1 BF16 ULP and compound
  (hidden max diff 12 at layer 35). Ops individually row-exact: RMSNorm, BF16 matmul, silu
  mul, embedding, RoPE, SDPA causal/row masks. The remaining source is inside the wheel's
  batched layer routes; same class as the documented standard verify limitation
  (`docs/kernel-flags.md`, 2026-11-15 split-rows receipt: "The whole verify pass is not
  bit-identical to plain decode in every measured cell").

### Goal G24 status on this hardware

- *Unit tests pass for draft/verify loop*: **yes** — 18 passed (contract + toy llama-arch
  greedy parity, suffix verification, tap capture, last-logits trim mirror, on pristine
  mlx-lm 0.31.3 and 0.32 series), plus the toy loop on the jw16 Vulkan stack.
- *Benchmark >= 2x tok/s on a standard 8B model at BF16 parity*: **not met on jw16 (M1 Max)** —
  best median 1.477x, and token parity holds in 1/48 arm-runs. The speedup ceiling is
  drafter acceptance (about 48% of emitted tokens come from drafts) times verify cost on
  this GPU; token parity needs row-exact dense-BF16 batch matmul routes (the 4-bit
  `QMV_BATCH`/`QMV_SMALL_T` analogue) or the lack of drift at the target host. A host with
  a faster GPU (e.g. M5 Max, not ssh-reachable from this lane) and, for `repeat_code`, a
  copy round that does not pay `dflash.observe` per copy (gate off 0.54x there) are the
  next levers.

### Reproduction

- Unit tests: `python -m pytest -q tests/test_dflash2_standard.py tests/test_inkling2_dflash2_patch.py`
- Bench: `python scripts/qwen3_dflash2_bench.py --target mlx-community/Qwen3-8B-bf16@85dd0f16bfe491befbc9cf0b4e966664236e5050 --drafter dflash2=RedHatAI/Qwen3-8B-speculator.dflash2@fccf7e06177d45fc6b5da8d57c341672079ea549 --tokens 256 --rounds 3 --out full.jsonl`
  (ran on jw16 in `~/scratch/g24-venv`, the branch series applied over mlx-lm 0.31.3, under
  `flock /tmp/m1-gpu.lock`; the guard-host queue stalled at load ~500 and a queued ticket
  was superseded by the locked run). Raw JSON lines: `full.jsonl` (`env` row carries the
  route pins and count).

## Verification gates

- `python3 scripts/qwen3_dflash2_bench.py --self-test`: `self-test: OK`.
- `python3 -m pytest -q tests/test_dflash2_standard.py tests/test_inkling2_dflash2_patch.py`
  (venv with `mlx` CPU wheel): `18 passed, 4 subtests passed`.
- `scripts/ci/mlx_lm_twin_sync.py check`: pass (52 twin pairs).
- Toy llama loop on the jw16 Vulkan stack (`scratch/toy_gpu_jw16.py`, kernels on):
  `parity ok / suffix ok 10 10 / capture ok / ok`.
