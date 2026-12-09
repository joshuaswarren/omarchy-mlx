# Inkling-2 MTP greedy exactness

Date: 2026-12-09. Machine: 16-inch M1 Max MacBook Pro (G13C), kernel `7.3.0-2-20261110.1-lab-ARCH`
(`linux-aurora 7.3.0.aurora6-1`), Borealis Vulkan `vulkan-aurora 26.3.0_devel.20261207.236187.ea19aab59df4-3`.
Model: `mlx-community/Inkling-2-Mini-4bit`, snapshot `9c0e2960609ba7cb40daf92c6f7bf8ed56e1dd62`, with
`mtp.safetensors`. mlx-lm 0.32.0 with each tree's patch series. Every run below used one boot
(`29d59f27-2815-48b5-b3a6-52fa71241dd3`), except the root-cause probes (`mtp-exact.jsonl`, `mtp-exact2.jsonl`),
which ran on wheel 8f4c8e0 one boot earlier.

## Question

Does greedy MTP decode (`mtp_generate_step`) emit the token ids of plain greedy decode (`generate_step`)?
On main 877e8bc it does not.

## Causes

1. **Prefill schedule.** `mtp_generate_step` ran the whole prompt in one forward pass. `generate_step` runs
   `prompt[:-1]` in its chunk schedule and then the last token as a one-token step. The first decode logprobs
   differ by up to 2.43 nats between the two schedules (`mtp-exact2.jsonl`, `plain_vs_plainP`).
2. **Decode SDPA route.** One row over 129-256 keys decoded alone takes the one-dispatch kernel. The same row in a
   verify round of 3 to 8 rows takes split-ms: pass 1 per 128-key block, then pass 2. The two disagreed in two
   places:
   - the one-dispatch kernel merged its two blocks in another order than pass 2;
   - the G13 compiler reassociated pass 1's sum of its four subgroup exp-sums to `((s3 + s0) + s1) + s2`
     (`p1-block-sum-nir.txt`, from `AGX_MESA_DEBUG=shaders`), while the one-dispatch kernel kept source order.

   Either one flips a bf16 output bit in some rows, and the next layers carry it into a different greedy pick.
3. **Sign of a zero.** With a sink far above every score, each block's term underflows to -0. Pass 2 adds the
   terms to the +0 values of its idle lanes and writes +0; the one-dispatch kernel wrote -0.

## Fix

- `sdpa_decode_single_ms_bf16_hd128.comp`: each 128-key block folds its warps as pass 1 does, and the blocks
  merge in pass 2's order, under `precise`. A zero total gets its sign cleared by its bits. A constant `+ 0.0`
  does not work: the compiler drops it (`single-ms-zero-sign-nir.txt`).
- `sdpa_decode_split_ms_p1.comp`: the warp fold and the subgroup-sum fold run under `precise`, so no compiler
  reorders them.
- MTP patch: prefill mirrors `generate_step` and calls its chunk-size helpers. `mlx_lm/__init__.py` rebinds
  `mlx_lm.generate` to the function, so the patch loads the module with `importlib`. A round drafts at most 7
  tokens (8 verify rows), the largest `q_len` the row-exact decode routes take. Inkling-2-Mini's MTP block size is
  8, so its drafts were already at most 7.

## Results

`masked verify rows` doctest: 96 cases, 432 rows; a row fails when any of its 3,072 bf16 outputs differs from that
token decoded alone. A second case (sink 120, values -1, 200 keys, 3 rows) checks that split-ms writes +0 and that
each row decoded alone writes the same bits.

| Tree | G13C failing rows | lavapipe (32 lanes) failing rows |
|---|---|---|
| main 877e8bc | 70 (80 outputs) | 63 (68 outputs) |
| cfe7eec (kernel merge order only) | 3 (3 outputs; the same 3 rows in 3 runs) | 0 |
| 6165d02 (and pass 1 `precise`) | 0 | 0 |
| 6165d02, sink case | 3 of 3 | 3 of 3 |
| c7a29ef (constant `+ 0.0`), sink case | 3 of 3 | 3 of 3 |
| 759b6c1 (sign cleared by bits), both cases | 0 | 0 |

CI (x86 lavapipe, 32 lanes) passes 432 of 432 at cfe7eec and 6165d02, and 436 of 436 (both cases) at 759b6c1.

Plain vs MTP greedy ids, first index where they differ (`none` = identical):

| Venv | Wheel | MTP patch | Tokens | code | chat | long |
|---|---|---|---|---|---|---|
| base | 877e8bc | main | 240 | 112 | 134 | none |
| mix | 877e8bc | head | 240 | none | 82 | 218 |
| head | ba895a8 (kernels of cfe7eec) | head | 240 | none | 199 | 125 |
| head | 6165d02 | head | 400 | none | none | none |
| head | c7a29ef | head | 400 | none | none | none |

At 6165d02 and c7a29ef the MTP logprobs equal plain decode's to 5 decimals on every token of the three prompts
(`max_drift` 0.0). The long prompt runs to 639 keys, so its rows cross the 128- and 256-key route changes.
759b6c1 changes only a total that is -0.

Plain decode speed, `decode_steady.py`, 320 tokens, 3 prompts x 3 rounds, legs A B B A (A = main 877e8bc,
B = 6165d02), median ms/token per leg:

| Prompt | A | B | B | A |
|---|---|---|---|---|
| chat | 22.119 | 22.071 | 22.058 | 22.107 |
| code | 22.125 | 22.081 | 22.073 | 21.998 |
| eng | 22.145 | 22.106 | 22.108 | 21.667 |

In the last A leg, eng in round 2 and all three prompts in round 3 ran at 21.61-21.67 ms/token; its other rounds
matched the first A leg. The code prompt's token digest matches between A and B; the chat and eng digests differ, as
the changed bits allow.

MTP speed, `mtp_speed.py`, 8 prompts x 256 tokens, one timed run per wheel after a warm run. "Split" is the first
index where the MTP ids leave plain decode's.

| Prompt | main MTP/plain | main tokens/round | main split | 6165d02 MTP/plain | 6165d02 tokens/round | 6165d02 split |
|---|---|---|---|---|---|---|
| code | 0.934 | 3.355 | 112 | 0.853 | 3.864 | none |
| chat | 1.186 | 2.452 | 134 | 1.396 | 1.759 | none |
| sql | 1.179 | 2.179 | 121 | 1.201 | 2.198 | none |
| story | 1.283 | 2.008 | 34 | 1.301 | 2.024 | none |
| facts | 1.308 | 1.821 | 32 | 1.285 | 1.875 | none |
| steps | 1.375 | 1.700 | 50 | 1.376 | 1.809 | none |
| french | 1.307 | 1.962 | 226 | 1.298 | 1.947 | none |
| compare | 1.232 | 2.056 | 80 | 1.290 | 2.040 | none |

Main's MTP text leaves plain decode's text on all 8 prompts, so after the split its rounds draft for other text.
Over the same 2,040 MTP tokens, main ran 968 rounds and 6165d02 ran 986. On this machine MTP is slower than plain
decode on 7 of the 8 prompts at both trees.

## Other suite results at 6165d02 and later

- `omarchy_sdpa_split_tests`: the one failing case fails on main too (`inkling_relative_attention prefill matches
  the composed float32 reference`).
- `omarchy_fused_chain_tests`: the same 8 failing cases as main. `sdpa online rope batch2` is flaky on both:
  failing assertions over three runs were 5, 1, 3 on main and 3, 0, 3 at 6165d02.
- `omarchy_capability_sim_tests`: the per-profile failures match main, except `split-p2 dynamic fold matches the
  composed route per profile`, which draws unseeded random inputs and fails on some runs on main too
  (m1-honeykrisp-fork: 1 of 3 runs on main, 1 of 3 at 6165d02).
- `test_mlx_lm_inkling2_mtp.py::test_mtp_cached_ctx_kv_matches_uncached` fails on main too (a broadcast of
  (8, 72) against (8, 10) at `mtp.py:228`; reproduced on CPU mlx 0.32.5). The other 13 tests in the two MTP test
  files pass at c7a29ef, among them `test_mtp_prefill_splits_the_prompt_where_generate_step_does`, which failed
  before the import fix (MTP prefill forward lengths [6] against generate_step's [3, 3]).

## Files

- `mtp_exact.py`, `mtp_exact2.py`: root-cause probes (prefill schedule, route override); output in
  `mtp-exact.jsonl`, `mtp-exact2.jsonl`.
- `mtp_exact3.py`: plain vs MTP greedy ids per prompt, with the draft-length histogram; output in `exact3-*.log`.
- `verify-rows-*.log`: the doctest runs in the first table.
- `abba.log`: the plain decode A B B A run.
- `p1-block-sum-nir.txt`: pass 1's compiled NIR on G13C before the fix. `%1538` loads the four subgroup exp-sums
  as one vec4, and `%1539`-`%1541` add them as `((w + x) + y) + z`.
- `mtp_speed.py`: plain vs MTP speed over 8 prompts; output in `speed-main.jsonl`, `speed-6165d02.jsonl`.
- `mtp_exact3.py`, `mtp_speed.py` and `provenance_gate.py`: the probes now refuse to measure unless
  `mlx_provenance.py` reports `verified=match`, and print its line first; the c7a29ef run in `row-val4.log` shows it.
- `row-*.log`: each lab row as run, with the `mlx_provenance.py` lines (`verified`, `dist_version`) for every venv
  before its measurements: `e2e` (cfe7eec), `e2e2` (6165d02), `val3` (400 tokens, flakiness), `speed`, `val4`
  (c7a29ef), `val5` (759b6c1 doctests).
- `single-ms-zero-sign-nir.txt`: the one-dispatch kernel's compiled total on G13C at c7a29ef and 759b6c1.
