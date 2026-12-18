# RTX 5060 Ti: QKV R2S16 helps at hidden width 4096, hurts at 2048 and 2560

**Result.** On the RTX 5060 Ti the QKV multi-weight R2S16 tile (admitted in the 2026-12-11 decode combo) is slower than the
generic R2S8W2 3w tile on the two smaller models and faster on the 9B. Isolated on one binary, with a warm leg and 12
interleaved legs per cell, with the full float32 logprob vector identical at every one of 128 decode steps:

| model (hidden width K) | ctx512, generic tile vs R2S16 | ctx2048, generic tile vs R2S16 |
|---|---|---|
| Qwen3.5-2B (2048) | **+1.29%** (205.91 → 208.56 tok/s) | **+0.75%** (172.16 → 173.44) |
| Qwen3-4B (2560) | **+1.61%** (131.06 → 133.18) | **+1.54%** (119.62 → 121.47) |
| Qwen3.8-9B (4096) | **−1.49%** (69.12 → 68.09) | **−4.87%** (57.11 → 54.33) |

So turning R2S16 off for the whole card would have cost the 9B up to 4.9%. The change scopes the existing gate to **K = 2048
and K = 2560**: those two widths take the generic tile, every other width (4096, and widths nobody measured) keeps R2S16, and
no other part reads the width. `MLX_OMARCHY_MULTI_R2S16` still wins in both directions.

## What changed

- `device.h`: `qmm_g14c_multi_r2s16_default_part(device, k)`, a width-aware overload next to the existing one-argument form
  (the same shape `qmm_resnorm_vec4_default(device, row_length)` already has). The one-argument form is untouched.
- `primitives.cpp`: the one production call site passes the group's `K`.
- `docs/kernel-flags.md`: the flag's default cell (it also said "off elsewhere" while RADV GFX1201 and this card were already
  admitted).
- Re-pinned: `proofs/verify_pin.py` (`device.h`, `primitives.cpp`) and the `device.h` digest in
  `receipts/2026-12-14-g14c-kvarn-k4v2-sdpa-parity.json`. `Dispatch.lean` models only the SDPA split-key gates and this diff
  touches none of them (0 `sdpa_split` or `split_wanted` lines, 0 shader files); the kvarn receipt is a G14C SDPA decode
  result whose shader and test are unchanged, and the new overload is proven to return the same answer as before for G14C.

## Bit exactness

`data/parity.jsonl` holds, for each model and depth, the sha256 of every decode step's full float32 logprob vector with R2S16 on
and off (`scripts/parity.py`, greedy, 128 steps, EOS cleared). All 6 cells (3 models x 2 depths, 12 runs): 128 of 128 steps
identical, identical ids. This is
a stronger check than the greedy-id digest the earlier 5060 Ti receipts used; every ABBA leg also carries one ids digest per cell.

## Speed

`scripts/abba5060.sh` and `scripts/abba9b.sh`: arm A is the shipped default, arm C is `MLX_OMARCHY_MULTI_R2S16=0`, one binary,
same prompt, one discarded warm leg, then `A C C A C A A C A C C A` (6 + 6 legs). `scripts/summarize.py data` regenerates:

```
model                      K   ctx    A med    C med     C/A  pair min  pair max  separation
Qwen3.5-2B-MLX-4bit     2048   512   205.91   208.56  1.0129    1.0041    1.0199  all C above all A
Qwen3.5-2B-MLX-4bit     2048  2048   172.16   173.44  1.0075    1.0048    1.0127  legs overlap
Qwen3-4B-4bit           2560   512   131.06   133.18  1.0161    1.0131    1.0210  all C above all A
Qwen3-4B-4bit           2560  2048   119.62   121.47  1.0154    1.0098    1.0283  legs overlap
Qwen3.8-9B-mlx-4Bit     4096   512    69.12    68.09  0.9851    0.9776    0.9902  all A above all C
Qwen3.8-9B-mlx-4Bit     4096  2048    57.11    54.33  0.9513    0.9470    0.9568  all A above all C
```

Every adjacent A/C pair points the same way in every cell. Two cells (2B and 4B at ctx2048) have overlapping legs; the gain
there is small (0.75% and 1.54%) and rests on the pair ratios, all above 1.

How the candidate was chosen: a first same-binary screen on Qwen3-4B (2 legs per arm per cell) compared the default with
`R2S8` 3-member (B) and plain `R2S8` (C); both read about +2% and are in `data/legs.jsonl` as `kind: screen`. That was a screen,
not a claim, and it came before the isolation across models.

## Profile

`MLX_OMARCHY_GPU_PROFILE` trace of Qwen3-4B decode (a diagnostic wheel; the profiler is compiled only into those),
summarized by `scripts/decode_census.py` and by `coreglass xray` (`data/decode-census.txt`, `data/coreglass-xray-ctx*.txt`):
224 dispatches per token, 6.5 ms of kernel time at ctx512 and 7.3 ms at ctx2048, and the QKV kernel
`QmmVecQ4MultiSubgroupBF16R2S16W2UpfrontFast3M` is 36 launches per token at about 55 µs, roughly 30% of decode kernel time.

**What the profile does not explain.** In the three-arm profiled legs the QKV kernel is about 55.6 µs (R2S16), 54.3 µs (R2S8
3M) and 54.7 µs (R2S8): a difference near 0.04 ms per token, against an end-to-end gap of about 0.16 ms per token on this
model. The kernel-level change explains a quarter of the gain; the rest is not attributed. I do not have a mechanism, and the
gate is written as a measured shape table, not a model. Profiling itself roughly doubles decode time (median inter-token 14.2 ms
at ctx512 and 15.0 ms at ctx2048 with the profiler on, against 7.6 and 8.4 ms in the benchmark legs), so per-kernel times
attribute work and do not predict release speed (Coreglass says the same in its own caveat).

GPU activity during the runs (`data/gpu-utilization.txt`, from `nvidia-smi --query-gpu` sampled through each run): up to
97–100% utilization, SM clock up to 2977 MHz, power up to 135 W.

## How the default was checked

The A/B arms are environment-forced on one binary, the same method the earlier 5060 Ti receipts used. Arm C
(`MLX_OMARCHY_MULTI_R2S16=0`) takes the exact branch the new default takes at K = 2048 and 2560, and arm A is the old default.
That equivalence is established by code and tests, not by running a wheel built from this commit:

- `scripts/k_gate_check.cpp` compiles against the real `device.h` and the wheel's mlx headers and runs 26 checks. Before the
  change it failed to compile (no overload); with a pass-through overload exactly the 2 width checks failed; with the change
  all 26 pass. 7 of 7 single-line breaks of the overload are caught.
- `overlay/tests/omarchy/test_capability_simulation.cpp` gets the same checks as a `TEST_CASE`; it parses and type-checks
  against the real headers here and runs in the backend CI gate.
- `tests/test_rtx5060ti_multi_r2s16_width_gate.py` pins that the production call site passes `K`, that the overload scopes
  exactly widths 2048 and 2560 to this part, and that the environment override is consulted first. 7 of 7 breaks are caught,
  including dropping the argument at the call site, which the C++ checks cannot see.

## Limits

- Three models, two depths, 128-token greedy decode, one slot, one prompt family (a repeated sentence; `prompts/`). K values
  between the measured ones (for example 3072) and below 2048 keep R2S16 as before; this receipt does not claim they behave
  like their neighbours.
- No candidate wheel was built from this commit, so there is no dispatch trace of the new default itself.
- Benchmark legs that exited with signal 139 after printing a complete result: 2 of the 12 screen legs (one per arm), and 2 legs
  of the first A/B run (the discarded warm leg of Qwen3.5-2B at ctx2048, and its measured leg 2 in arm C, which is in the table).
  The result lines are intact in every case (same ids digest as the rest of the cell); I did not find the cause.
- 78 legs produced a result across the two A/B runs: 52 in the first and 26 in the rerun. The first run's 26 Qwen3.8-9B legs and
  4 parity runs failed immediately for want of a chat template and produced no result; they are not used. The rerun passes
  `--raw-prompt` and all 26 legs and 4 parity runs exited 0.
- The 9B has no chat template, so its legs use `--raw-prompt`; the other two use the chat template. Cells are compared only
  against themselves.

## Environment

NVIDIA GeForce RTX 5060 Ti 16 GB (device string as the loaded binary reports it) on a Thunderbolt dock behind an aarch64
Linux host, driver 620.73.04, kernel 7.3.0-6-2-egpu-ARCH. `mlx-omarchy 0.32.4.dev202612160710+diag.4914025` (provenance
`verified=match` against the wheel file on every benchmark leg), `mlx-lm 0.32.0` with this repository's patch series applied
(`scripts/apply-mlx-lm-patches.sh`; the profiler harness refuses an unpatched build). `MLX_DISABLE_COMPILE=1`,
`MLX_OMARCHY_UCLAMP_MIN=1024`, the NVIDIA Vulkan ICD with `MLX_OMARCHY_ALLOW_NON_APPLE=1`.

## Files

- `data/legs.jsonl`, `data/parity.jsonl`: every leg and every per-step hash behind the tables above.
- `data/decode-census.txt`, `data/coreglass-xray-ctx512.txt`, `data/coreglass-xray-ctx2048.txt`, `data/gpu-utilization.txt`.
- `scripts/`: the run scripts (set `WORK`, `PROMPTS`, `MODELS`, `REPO`, `GPU_LOCK`; see the header of each), `parity.py`,
  `decode_census.py`, `extract_legs.py`, `summarize.py`, `k_gate_check.cpp`.
- `prompts/`: the two prompts every leg used.
