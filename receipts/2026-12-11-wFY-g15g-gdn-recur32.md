# wFY: G15G (Apple M3) maskless GDN prefill -> recur32 mode 2

## Claim

G15G fell to `gdn_recur32_default_mode`'s zero default for maskless prefill.
Measured on the real part: mode 2 gives **+4.15% pf512 and +3.93% pf2048**
prefill on Qwen3.8-2B-4bit wheel against wheel (env arms: +3.99% / +3.90%),
8/8 interleaved legs per cell, identical greedy ids at both lengths, every
B leg above every A leg.

Mode 1 is as fast (+3.49% / +3.64%) but changes the greedy ids of the
464-token prompt (`4efca91cfe606e7b` -> `b466b7494de17dbc`), so it stays
opt-in, as #2169 left it for this part.

Admission: `!has_mask && G15G -> 2`. Masked prefill stays 0 (unmeasured).
`MLX_OMARCHY_GDN_RECUR32` is unchanged as the override.

## Environment

- Board: MacLab V2 `m3air`, "Apple M3 (G15G C0)" (`vulkaninfo` deviceName;
  `gpu_cores` 10), 8 CPU cores, 15 GB RAM, on AC. Kernel
  `7.3.0-11-1-ARCH`, boot `d056aa63-a0af-4b13-a27c-65760ba496d8`.
- Mesa: Borealis `26.3.0-devel (git-78d870ebcc3)`, packages `mesa-aurora`
  and `vulkan-aurora` `1:26.3.0_devel.20261208.236031.78d870ebcc3-1`.
- A wheel: `mlx_omarchy-0.32.4.dev202612120330+4b782fd-cp314-cp314-linux_aarch64.whl`,
  sha256 `776ef002c81905de8d7e48646e1b62768ddabcb74e76301c2d2d4ff82acb7270`,
  origin/main `4b782fd6b68481cdaadda9ff9c1416d7fd50f162`.
- B wheel: `mlx_omarchy-0.32.4.dev202612120409+2cffa5c-cp314-cp314-linux_aarch64.whl`,
  sha256 `df5343bd8d06f45d97cf030381b5bcedfef6682e357bbd2b363c2dac9c80d43b`,
  A's tree plus exactly this PR's test and gate commits, applied on the build
  host with `git am` (which re-commits them, hence the `2cffa5c` in the name).
  Its `overlay/mlx/backend/omarchy/device.h` is byte-identical to this PR
  head's: sha256
  `659a87210e8f2362adbb5918a33d4abbef0c1b930d8bbf371d9ed45bd14437ae`.
  The branch was rebased onto main `957939c` before the PR was opened; the
  two commits main gained in between touch none of the four files changed
  here.
- Both wheels: `scripts/build-wheel.sh`, clean trees, built on jwm1 (13-inch
  M1, kernel `7.3.0-6-1-ARCH`) because the Air has no ninja, Vulkan headers or
  OpenBLAS and is left untouched; carried to the Mac over the HF transport
  dataset with the sha256 checked at every hop. Each venv: the wheel,
  `mlx-lm==0.31.3` with the vendored serve patches, `transformers==5.16.1`.
- Model: `SiddhJagani/Qwen3.8-2B-mlx-4Bit`
  `0867d98bfb174b042d88461c0e7c97b86b34b381`.
- Harness: `scripts/bench_decode.py`, `--temp 0`, 64 generated tokens,
  `MLX_DISABLE_COMPILE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1`, one fresh
  process per leg with `--wheel` pinning provenance (the bench refuses to emit
  a rate against another binary), one discarded warm-up leg per arm, then 8
  measured legs in order A B B A A B B A. The driver is archived with the
  run's notebook entry.
- Prompts: 464 and 1974 prompt tokens after the chat template, built by
  joining fixed records of one prompt set with newlines.

## Numbers (prefill tok/s, interleaved ABBA)

Env arms on the A wheel, B adds `MLX_OMARCHY_GDN_RECUR32=2`:

pf512 (464 prompt tokens), 4 pairs:

| pair | A mode 0 | B mode 2 |
|-----|----------|----------|
| 1   | 247.4194 | 256.6390 |
| 2   | 247.2051 | 257.1784 |
| 3   | 247.0358 | 256.9680 |
| 4   | 246.5237 | 257.0024 |

median 247.1205 -> 256.9852 = **+3.99%**, 8/8 legs, decode 18.0527 -> 18.0431.

pf2048 (1974 prompt tokens), 4 pairs:

| pair | A mode 0 | B mode 2 |
|-----|----------|----------|
| 1   | 258.8561 | 269.1952 |
| 2   | 258.6914 | 269.0898 |
| 3   | 258.5175 | 268.6318 |
| 4   | 258.9466 | 268.5463 |

median 258.7738 -> 268.8608 = **+3.90%**, 8/8 legs, decode 17.5871 -> 17.5678.

Matched wheels, no env overrides (A venv on the A wheel, B venv on the B wheel):

pf512:

| pair | A wheel 4b782fd | B wheel PR head |
|-----|-----------------|-----------------|
| 1   | 246.5109 | 257.1701 |
| 2   | 246.7329 | 256.3468 |
| 3   | 247.3773 | 257.0688 |
| 4   | 246.9656 | 257.1426 |

median 246.8492 -> 257.1057 = **+4.15%**, min-B above max-A, decode
17.9245 -> 17.9433 (+0.10%).

pf2048:

| pair | A wheel 4b782fd | B wheel PR head |
|-----|-----------------|-----------------|
| 1   | 258.4764 | 268.6136 |
| 2   | 258.6166 | 268.4657 |
| 3   | 258.6485 | 268.9691 |
| 4   | 258.7262 | 269.0138 |

median 258.6326 -> 268.7914 = **+3.93%**, min-B above max-A, decode
17.5755 -> 17.5622 (-0.08%).

`ids_sha256_16` in all four cells: `4efca91cfe606e7b` at 464 prompt tokens
and `bb824943fe8ecb90` at 1974, on every leg of every cell, A and B alike.

## Mode 1 on the same part (not admitted)

| arms | pf512 | pf2048 | ids |
|------|-------|--------|-----|
| mode 0 -> mode 1, A wheel | 247.0742 -> 255.697 (+3.49%) | 258.5122 -> 267.9288 (+3.64%) | pf512 diverges (`4efca91c` -> `b466b749`), pf2048 identical |

## Under the bar on this part (same session, 8/8 legs, ids identical)

Uniform `MLX_OMARCHY_BATCH_WORK` over the shipped G15G row `{8000}`:

| model, prompt | dose | decode | prefill |
|---------------|------|--------|---------|
| Qwen3.8-2B-4bit, 464 | 5000 | -0.40% | -2.85% |
| Qwen3.8-2B-4bit, 464 | 15000 | +0.52% | +1.90% |
| Qwen3.8-2B-4bit, 1974 | 15000 | +0.09% | +1.66% |
| Qwen3.8-2B-4bit, 1974 | 25000 | +0.83% | +2.55% |
| granite-4.0-1b-4bit, 457 | 5000 | -0.39% | -1.95% |
| granite-4.0-1b-4bit, 457 | 20000 | +0.61% | +1.51% |
| granite-4.0-1b-4bit, 457 | 40000 | -0.19% | +1.23% |
| granite-4.0-1b-4bit, 457 | 80000 | +0.09% | +0.64% |

So the G15G row keeps `{8000}` and its unset fields. `Qwen1.5-MoE-A2.7B-Chat-4bit`
could not run here: 8.50 GB of weights fail with
`VK_ERROR_OUT_OF_DEVICE_MEMORY` at 7996526592 bytes active, so the MoE doses
were read on granite-4.0-1b-4bit instead, which is too small to stress the
budget.

## Verification

- Standalone compile of `gdn_recur32_default_mode` out of this PR's
  `device.h` (g++ -std=c++20): 16/16 truth-table rows (G15G maskless 2,
  masked 0, coopmat-disabled 0; G15S 0; G16G 1; G16C and G16S 2; G13C 1
  maskless and 2 masked; G13G 1; G14C 1; G17S 0; RADV NAVI33 2; llvmpipe 0).
  The same harness on main's header fails on both G15G rows.
- `test_capability_simulation.cpp`: case `G15G takes recur32 mode 2 on
  maskless GDN prefill` added; the G16G case's G15G sibling assertion moved
  from 0 to 2.
- The whole simulation-test unit does not compile on main at 4b782fd: a
  syntax-only compile of the unit lists 20 error lines, all in two other
  cases (lines 2566-2581 and 3248-3257, names missing their `omarchy`
  qualification), and none inside the G15G case (lines 2972-2984). The
  workflow does not build this target, which is how that went unnoticed.
- So the new case was run for real outside the unit: its exact text plus the
  gate's exact text, compiled as a standalone doctest program on jwm1.
  Against this PR's gate: 1 case, 7/7 assertions, SUCCESS. Against main's
  gate: the same program fails on `CHECK(gdn_recur32_default_mode(g15g,
  false, false) == 2)` with `0 == 2`.

## Protocol notes

- 21:54-21:55 CST: the lab API returned 502 four times; two cells overlapped
  on the GPU and were discarded, then rerun alone.
- 22:03-22:09 CST: another lane's sweep ran on the same leased Mac beside
  these cells; five cells were contaminated (one out-of-memory) and were
  discarded, then rerun alone. Every cell in this receipt ran with no other
  bench on the box; the driver checks for one between legs.


## Probe naming and scope (review fix)

The `pf512` / `pf2048` labels in the tables above are the **464-token
and 1974-token standard bench prompts** of this session, not the
arithmetic-prompt series of
`receipts/2026-12-11-g15g-m3air-audit.md` (its `p512 arith` /
`p2048 arith` cells). The two series are different probes.

Consequences, stated plainly:

- The audit's recorded objection — the **p2048 arithmetic-prompt digest
  divergence under recur32** (where mode 1 and mode 2 legs agreed with
  each other on every cell) — has **not** been re-run on the admission
  wheel in this session. It stands as recorded, and mode 1 keeps its
  opt-in.
- Mode 2's admission here rests on the 464- and 1974-token standard
  prompts only (8/8 interleaved legs, identical ids per length). Until
  the arithmetic-p2048 cell is re-run on the admission wheel, mode 2's
  parity claim is scoped to those standard-prompt lengths.
- The audit's `p512 arith` cell was digest-equal on the old wheel while
  this session's 464-token standard prompt diverges on mode 1 against
  the main wheel (`4efca91c` -> `b466b749`) — different prompt series
  and different wheels; the records disagree with each other rather than
  with themselves, and both are kept as written.
- Untested model: everything above is SiddhJagani/Qwen3.8-2B-mlx-4Bit.
  Qwen3.5-9B (the H392 path) flipped tokens under recur32 on G13G and
  G17P; it is untested on G15G, so the admission and the scoping above
  cover Qwen3.8-2B-4bit only until a second-model digest lands.
