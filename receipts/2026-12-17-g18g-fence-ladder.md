# G18G (Apple M6) prefill step cap 64 to 256: +22% (Qwen3-8B) and +16% (Qwen3-14B) prompt tok/s, greedy ids identical, not 0-ULP on the 8B

Date: 2026-12-17 (UTC). Hardware: Apple M6 Mac mini, internal GPU `Apple M6 (G18G B1)`, kernel
`7.3.0-m6-union+`, boot `64fcdda3`, 32 GB. Wheel: release build of `origin/main` at `0d8d5d3276`
(`mlx_omarchy-0.32.4.dev202612171214+0d8d5d3276`, sha256 `8a4ca7c3...a058018bc`). mlx-lm: PyPI 0.32.0 plus the
vendored patch series. Every GPU run went through the lab's GPU queue.

## Result

`_OMARCHY_FENCE_STEP_CAP_BY_DEVICE` has no G18G row, so a G18G prefill that names no step runs in 64-token chunks
("every unlisted part keeps 64"). This adds the row `("G18G", 256)`.

Strict interleaved ABBA (B A A B, three rounds, a fresh process per leg), prompt tok/s of a 2048-token prompt, default
path with no explicit step. A is the patch series as on main, B the same series with the row:

| Model | A (step 64) median | B (step 256) median | B / A (medians) | B / A per round | peak GiB A / B |
|---|---|---|---|---|---|
| Qwen3-8B-4bit | 92.33 | 112.69 | 1.2206 | 1.2334, 1.2342, 1.2144 | 4.78 / 5.88 to 6.20 |
| Qwen3-14B-4bit | 57.30 | 66.64 | 1.1629 | 1.1971, 1.1503, 1.1457 | 9.04 to 9.15 / 10.24 to 10.72 |

Every leg records the step it resolved (`resolved_steps`: A `[64]`, B `[256]`) and the `mlx_lm` tree it loaded. Zero DRM
scheduler timeouts in all 24 legs, and greedy ids (16 tokens) identical in every leg of both arms.

**This is not 0-ULP on the 8B.** See "Numerics". The 14B is bit-identical between the arms.

## Do the M5 wins generalize? No

#2541, #2546 and #2547 are all gated on `device_name.find("G17C")` in `gather_tile_policy.h`, and the dense Q4 NAX
tile (#2547) only exists on the NAX path. A traced Qwen3-8B prefill on this board runs `QmmPrefillFmaBF16`, the scalar-FMA
qmm (`kernel-mix-qwen3-8b.txt`); the complete histogram has 25 to 26 distinct kernels per step and not one cooperative-matrix
or NAX name (`kernel-set-check.txt`). I did not determine whether the
board lacks cooperative-matrix support or the driver does not advertise it. The router and gather tiles are not in a dense
model at all, so those two were not testable on these models.

The GPU profiler cannot attribute time per kernel here: `MLX_OMARCHY_GPU_PROFILE` on this board prints "board cannot carry
per-submission timestamps; host costs only" at every step (`gpu-profile-stderr.txt`). The per-kernel evidence in this receipt
is dispatch counts from `MLX_OMARCHY_TRACE_DISPATCH`, not GPU time.

## Ladder (no ABBA; the screen that chose the row)

`ladder-table.txt`, one process per rung, 3 reps, median of the reps, same prompt, explicit step except `default`:

| Qwen3-8B-4bit | tok/s | vs 64 | peak GiB | first-token logprobs | greedy ids |
|---|---|---|---|---|---|
| default | 95.83 | 1.000x | 4.779 | `7db1b4e6fffc12de` | `350fa051a349b1f2` |
| 64 | 95.79 | 1.000x | 4.776 | `7db1b4e6fffc12de` | `350fa051a349b1f2` |
| 128 | 110.49 | 1.153x | 5.15 | `5d3554411856bfac` | `350fa051a349b1f2` |
| 256 | 115.43 | 1.205x | 5.97 | `5d3554411856bfac` | `350fa051a349b1f2` |
| 512 | 119.38 | 1.246x | 8.02 | `5d3554411856bfac` | `350fa051a349b1f2` |

| Qwen3-14B-4bit | tok/s | vs 64 | peak GiB | first-token logprobs | greedy ids |
|---|---|---|---|---|---|
| default | 57.01 | 1.027x | 9.172 | `6dc8912fc6c0ae92` | `350fa051a349b1f2` |
| 64 | 55.52 | 1.000x | 9.132 | `6dc8912fc6c0ae92` | `350fa051a349b1f2` |
| 128 | 59.43 | 1.070x | 9.088 | `6dc8912fc6c0ae92` | `350fa051a349b1f2` |
| 256 | 67.65 | 1.219x | 10.598 | `6dc8912fc6c0ae92` | `350fa051a349b1f2` |

`default` equals step 64 on both models (same first-token logprobs and ids, tok/s within run-to-run noise: the 14B's two
step-64 runs differ by 2.7%, which is why the ABBA is the number to quote). 512 was run on the 8B only.

Why 256 and not 512: the 8B gains 3.4% more at 512 for 2.0 GiB more peak, and a 14B chunk at 512 would be about 7.7 s,
which this receipt did not run. 256 is the largest step measured on both models, and the one G17C ships.

## Numerics

Greedy ids over 16 tokens are identical at every rung and in every ABBA leg of both models. The first-token logprobs
(the vocabulary-sized vector after the prefill) are a stricter test, saved per rung (`first-token-logprob-diff.txt`):

- **Qwen3-8B-4bit: step 64 differs from 128, 256 and 512**, which agree with each other bit for bit. 61,467 of 151,936
  entries differ; the largest difference is 0.5, and 0.25 among the 100 most likely tokens (one or two bf16 steps of a logit at
  that size). The top-1 token and the top-5 set are the same.
- **Qwen3-14B-4bit: bit-identical** at default, 64, 128 and 256.

So the row is not 0-ULP against today's default on the 8B. What the traces show changes between step 64 and 128 on the 8B
(`kernel-mix-qwen3-8b.txt`, wheel `0.32.4.dev202612170403+9fe37e0c0`, explicit steps, unpatched mlx-lm 0.32.2): the traced
512-token prefill runs 560 `FastAddRmsNormAppleBF16` dispatches at step 64 and none at 128 or 256, where
`FastRmsNormBF16` (284 and 142) and more `BinaryVecBF16` run instead. That is the visible difference in kernels; I did not
force the fused add+norm on at step 128 to show it alone accounts for the bits, so it is a lead, not a cause.

G17C's ladder accepted the same kind of change ("decode after prefill-2048 changes ids with chunk size ... expected
chunk-size numerics divergence", `receipts/2026-12-16-g17c-fence-ladder.md`). Whether G18G takes it is a numerics decision
for the maintainers, not something this receipt settles.

## Fence safety, and its limits

The cap exists because the Linux/Vulkan DRM scheduler times out a job at 1000 ms. What was measured:

- `dmesg` was readable (1,694 lines at the start of the ladder), and the count of `Job timed out on the DRM scheduler` /
  `GPU timeout` lines was taken before and after every rung and every leg: **0 throughout** (9 ladder rungs, 24 ABBA legs).
  The ticket wrapper's own counter agrees (`GPU-TIMEOUTS ... delta=0`).
- The longest chunk run was a 14B chunk at 256: 256 tokens at about 67 tok/s, about 3.8 s of wall. One chunk is about one
  submission (the traced 512-token prefill shows one submit per chunk), so a submission of that length ran without a timeout
  line.
- **There is no per-job GPU time**: the profiler cannot time submissions on this board (above), so unlike the G17C ladder
  there is no "longest GPU job" column, and a chunk may be more than one job. The evidence is the absence of timeout lines,
  not a margin under 1000 ms.

## Memory

Peak allocator, GiB, same prompt: 8B 4.78 to 5.97 (ladder) and 4.78 to 5.88 to 6.20 (ABBA); 14B 9.13 to 10.60 (ladder) and
9.04 to 9.15 to 10.24 to 10.72 (ABBA). The cap is a ceiling: `_omarchy_prefill_step` returns `min(memory ladder, cap)`, so
less headroom still gives a smaller chunk, and an explicit `prefill_step_size` still wins.

## Setup

- Arms: two fresh `mlx_lm` trees (PyPI 0.32.0 plus the series, applier exit 0, no failed patches) built from main's patch
  files (A) and the PR's (B). They share one `mlx` and `mlx_omarchy` wheel; `PYTHONPATH` picks the tree. The two trees differ
  in exactly one file, `generate.py`, and its diff is the six added lines of the row. An earlier attempt that cloned an
  already-patched venv and reinstalled mlx-lm left residue from the first application, failed to apply the series, and was
  discarded.
- Prompt: 2048 tokens of one repeated English paragraph (`scripts/ladder.py`), greedy, 16 new tokens, one warm-up pass per
  process, then the timed reps (2 per leg for the 8B, 1 per leg for the 14B). `MLX_DISABLE_COMPILE=1`, offline.
- Prompt tok/s is mlx-lm's `prompt_tps` for the 2048-token prompt. Raw legs: `abba-qwen3-8b-legs.jsonl`,
  `abba-qwen3-14b-legs.jsonl`; summaries and the per-leg timeout lines beside them.
- The scripts are in `scripts/`; set `WORK` (output directory), `BASE_VENV`, `ARMS` (the two `mlx_lm` trees as `$ARMS/lm-A` and
  `$ARMS/lm-B`) and `HF_HOME` to run them.

## Not covered

- One prompt shape (2048 tokens of repeated text) on two dense Q4 models. Other prompts, contexts above 2048 (where the
  memory ladder may choose less than 256), hybrid and MoE models and the Qwen3.8 family were not run: this board's model cache
  has no Qwen3.8-4B or 9B, and a Qwen3.5-4B run on stock mlx-lm prefilled at 16 tok/s with the environment warning that it has
  no omarchy hybrid patches, which is not a measurement of this lever.
- 512 and above on the 14B; a soak or concurrent-decode run at step 256; other G18 parts, which keep 64 until measured.
- The driver (ICD) in use was whatever the board boots with; it was not recorded in these runs.
- To get 64 back on a G18G, pass `prefill_step_size=64`. `MLX_OMARCHY_FENCE_CAP=0` removes the cap altogether and leaves only the
  memory ladder (up to 2048 given headroom); it is not a rollback to the previous G18G default of 64.
