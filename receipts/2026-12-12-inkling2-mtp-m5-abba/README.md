# Inkling-2-Mini MTP draft+verify: M5 Max (G17C) greedy verify + ABBA decode

M5 Max leg of the DSpark MTP head (`mtp.safetensors`,
`Inkling2ForConditionalGenerationMTP`: 3-layer drafter, hidden-state taps
at loop visits 5/23/41/48, markov_rank 256 `rnn_hidden` head, block_size
8). Complements the M1 Max verify/ABBA receipt in
`receipts/2026-12-08-inkling2-oq4e-mtp/`.

## Environment

- **Host:** `m5max` (redacted), Omarchy Linux `aarch64`
- **Chip / GPU:** Apple M5 Max (`G17C B1`), reported by `bench_decode`
- **Kernel:** `7.3.0-k114c-ARCH-m5-3in1r2`
- **Mesa:** `mesa-aurora 1:26.3.0_devel.20261208.236031.78d870ebcc3-1`
- **Vulkan ICD:** `/usr/share/vulkan/icd.d/asahi_icd.aarch64.json` — the
  packaged Honeykrisp ICD found no supported device on this host and the
  loader fell back to the system ICD (first line of every leg's log).
- **Wheel provenance (`scripts/mlx_provenance.py`):**
  `mlx-omarchy 0.32.4.dev202612031906+9a89fad90`,
  `verified=match` (`libmlx.so=sha256:8b9cf42841721799`,
  `core.cpython-314-aarch64-linux-gnu.so=sha256:394de24066e5d6d7`)
- **mlx_lm:** packaged `0.31.3` shadowed by `PYTHONPATH` with the patch
  series applied at omarchy-mlx `e9dc2a8eb` — byte-identical to main
  `afd660bba` for every patch file touching `models/inkling2/` or MTP;
  the only patch delta between the two commits is the unrelated
  `mlx-fast-exl3-gemv-mr.patch`.
- **Target model:** `mlx-community/Inkling-2-Mini-4bit` (snapshot
  `9c0e2960609ba7cb40daf92c6f7bf8ed56e1dd62`)
- **MTP draft weights:** `mtp.safetensors`
  `sha256=7c3b651317f01f73bcf4e1dceba66ef8b7e1a1eac6bc171e882e690a4b10a1d2`
  (identical file in the 4bit and oQ4e-mtp repos)
- **Placement:** `uclamp_min=1024` via `perf_placement.apply_from_env`
- **GPU exclusion:** `/tmp/m5-gpu.lock` held with `flock` for the whole
  run

## Procedure

`scripts/inkling2_mtp_abba.py --model <4bit snapshot> --prompt "Write a
haiku about the sea." --tokens 128 --cycles 2` — 8 legs alternating
greedy / mtp / mtp / greedy per cycle, each leg a `bench_decode.py`
subprocess, 4-token warmup, decode pinned at 128 tokens (`--temp 0`).
Full command line and per-leg output: `abba-m5-g17c.log`; machine row:
`abba-m5-g17c.jsonl`; one full `--mtp` leg with provenance line:
`leg-mtp-full.log`.

## Result

- **Verify GREEN:** identical `ids_sha256_16 = e7582e1d53847031` on all
  8 legs (first `[200001, 200008, 371]`, last `[149881, 19, 196977]`).
  Draft+verify emits the greedy token ids exactly.
- **Speed:** greedy median **71.23 tok/s**, mtp median **54.83 tok/s**
  -> **0.7698x**. Draft-accept median 19 of 128 emitted tokens
  (17/21/44/17 across legs). At this head and wheel the verify pass
  costs more than the draft accepts back; the number is reported as
  measured, matching the M1 Max shape (0.7597x).

## Packaged-venv control (verify RED at the Dec-3 mlx_lm)

The same 8-leg run against the packaged venv's bundled `mlx_lm`
(`omarchy-mlx 0.7.56-1`, Dec-3 patch vintage, same wheel, same model)
produced two digests — greedy `e7582e1d53847031` vs mtp
`91e03feff5eaac7d` — i.e. draft+verify was **not** greedy-exact on that
Python vintage, deterministically (4/4 legs per arm identical). The
wheel itself is not implicated: shadowing only `mlx_lm` with the current
series on the same wheel restores exact verify. The packaged install's
bundled `mlx_lm` predates the merged decode-path fixes that keep k-row
verify and one-row greedy bitwise-aligned; it needs a re-patch before
its `--mtp` arm can be trusted on this host.
