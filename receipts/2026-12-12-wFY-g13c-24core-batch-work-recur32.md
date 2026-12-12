# wFY: G13C 24-core (m1max14) batch-work row and recur32 mode transfer — row holds for dense, mode 2 flat, q4-MoE budget is model-dependent

## Claim

The `kBatchWorkCalibration` G13C row `{80000, 15000, 40000, 20000}` and the
maskless recur32 mode-1 default were calibrated on other hardware. Measured
on the 24-core 14-inch M1 Max (`m1max14`, "Apple M1 Max (G13C C0)", 24 GPU
cores), MacLab V2, with the wheel from unmodified main `a439cf4f8`:

- **Dense decode and prefill budgets hold.** Every uniform
  `MLX_OMARCHY_BATCH_WORK` dose tested is worse than the row on
  Qwen3.8-2B-4bit (decode -0.3% to -11.1%, prefill -7.5% to -12.9%).
- **recur32 mode 2 is flat against the shipped mode 1** (+0.4% pf512, +0.6%
  pf2048 on Qwen3.8-2B-4bit), so mode 1 stands. Forcing mode 0 is 4.4%
  slower at both prompt lengths, which confirms the default is mode 1.
  Greedy ids are identical in modes 0, 1 and 2.
- **The `moe_q4_decode_budget` field does not transfer across models.**
  Qwen1.5-MoE-A2.7B-4bit decode peaks near a uniform 60000: +6.8% decode and
  +5.8% prefill against the row, ids identical on every leg. The row's 20000
  was calibrated on Qwen4-35B-A3B-oQ4e, where 40000 measured 3.5% below
  20000 (`receipts/2026-12-06-g13c-moe-q4-decode-budget-20000`). One shared
  field cannot serve both, and submission tails were not measured here, so
  **the row is unchanged**.

No gate clears the >=3%-with-parity-and-tails bar. Nothing in `device.h` or
`encoder.h` changes behaviour; the two comment additions point here.

## Numbers — Qwen3.8-2B-4bit, uniform dose against the row

4-pair warm ABBA, 8 measured legs, fresh process per leg, greedy, 64
generated tokens. A = row defaults (decode 80000, prefill 15000).

| dose | prompt tokens | decode tok/s A -> B | delta | prefill tok/s A -> B | delta |
|---|---|---|---|---|---|
| 5000 | 464 | 153.46 -> 136.48 | -11.06% | 696.87 -> 644.65 | -7.49% |
| 40000 | 464 | 153.35 -> 150.72 | -1.71% | 697.17 -> 626.75 | -10.10% |
| 160000 | 464 | 153.36 -> 152.85 | -0.33% | 697.37 -> 607.55 | -12.88% |
| 5000 | 1974 | 141.14 -> 128.83 | -8.72% | 720.76 -> 655.30 | -9.08% |

`ids_sha256_16` `4efca91cfe606e7b` (464) and `bb824943fe8ecb90` (1974) on
every leg, every dose.

## Numbers — recur32, Qwen3.8-2B-4bit, `MLX_OMARCHY_GDN_RECUR32` against the default

| B arm | prompt tokens | decode tok/s A -> B | prefill tok/s A -> B | ids |
|---|---|---|---|---|
| mode 0 | 464 | 153.39 -> 153.71 (+0.21%) | 698.35 -> 667.84 (-4.37%) | identical |
| mode 0 | 1974 | 141.14 -> 140.90 (-0.16%) | 720.05 -> 688.63 (-4.36%) | identical |
| mode 2 | 464 | 153.84 -> 153.93 (+0.05%) | 699.68 -> 702.34 (+0.38%) | identical |
| mode 2 | 1974 | 141.27 -> 140.70 (-0.40%) | 720.77 -> 725.39 (+0.64%) | identical |

The same two digests as the dose cells: modes 0, 1 and 2 agree on this part.

## Numbers — Qwen1.5-MoE-A2.7B-4bit, uniform dose against the row

A = row defaults (decode 80000, prefill 15000, moe_q4 20000). The override is
one number for all four budgets, so a row is "uniform n", not one field.

| dose | prompt tokens | decode tok/s A -> B | delta | prefill tok/s A -> B | delta |
|---|---|---|---|---|---|
| 5000 | 445 | 93.90 -> 77.52 | -17.44% | 320.87 -> 303.84 | -5.31% |
| 20000 | 445 | 93.92 -> 93.91 | -0.01% | 320.63 -> 328.82 | +2.55% |
| 30000 | 445 | 93.76 -> 98.24 | +4.78% | 320.88 -> 335.68 | +4.61% |
| 40000 | 445 | 93.89 -> 98.18 | +4.57% | 321.18 -> 340.23 | +5.93% |
| 60000 | 445 | 93.67 -> 100.06 | +6.82% | 320.09 -> 338.76 | +5.83% |
| 80000 | 445 | 94.04 -> 94.70 | +0.70% | 321.23 -> 322.86 | +0.51% |
| 40000 | 1868 | 81.41 -> 86.92 | +6.76% | 311.90 -> 329.00 | +5.48% |

Every B leg above every A leg in the four +4% to +7% rows.
`ids_sha256_16` `ad7461aee0c23462` (445) and `85cb2c301bf915a2` (1868) on
every leg, every dose.

Reading the curve: at a uniform 20000 the dense decode budget also drops from
80000 to 20000 and decode does not move (93.92 -> 93.91), so the decode gain
at 30000-60000 belongs to the q4 field, and the prefill gain to the prefill
field (15000 -> 40000-60000). Both optima differ from the dense model's on
the same box (prefill 15000; 40000 is -10.1% on Qwen3.8-2B).

## Not measured here

- **Submission tails.** This bench records throughput only. A batch-work row
  is admitted on decode submission p50 in the 2-6 ms band with p99 at or
  under about 40 ms (`encoder.h`), so the MoE gain above is a lead, not an
  admissible row change.
- **Qwen4-35B-A3B-oQ4e on this part.** It is the row's q4 calibration model
  and the one that would regress if the shared field moved; it was not run
  (not downloaded, and likely above this box's heap budget).
- **The nvfp4 MoE decode budget.** `mlx-community/Inkling-2-Mini-4bit`
  (about 17.3 GB resident) fails to load: `vkAllocateMemory failed:
  VK_ERROR_OUT_OF_DEVICE_MEMORY (request=369098752 bytes; active=16127254x)`
  on all three doses. The device heap budget on this 31 GB box is about
  16.1-16.5 GB.
- **Masked prefill** on this part.

## Next lane

1. To ship the q4-MoE gain: a per-part or per-model split of
   `moe_q4_decode_budget` (24-core and 32-core M1 Max share the `G13C`
   substring), submission tails on both parts, and the 35B-A3B model on a
   box that holds it.
2. Dense and prefill budgets on this part need no retest: 5000, 40000,
   160000 (decode) and the same values (prefill) are all below the row.

## Provenance

- Wheel: `mlx_omarchy-0.32.4.dev202612120522+a439cf4-cp314-cp314-linux_aarch64.whl`,
  sha256 `3781fa22ee0bb53c8c87eaf44b93f1c242756e0132a7964e70ed04bb6cd6cdb4`,
  unmodified main `a439cf4f8dc655afe3ff88e78359204ce8de8634`, built by
  `scripts/build-wheel.sh`; libmlx and core.so sha256 match on every leg.
- Harness: `wfy_abba.py` over `scripts/bench_decode.py` at the same commit,
  `mlx-lm 0.31.3` with the vendored patches, `transformers 5.16.1`.
- Box: kernel `7.3.0-11-1-ARCH`, mesa-aurora
  `26.3.0_devel.20261205.235444.2ca4e495d9e`, boot id
  `c693c51b-be7d-4b9d-b5b0-897d4e5bd92b`, 10 CPU, 31 GB RAM, no other bench
  process during the run (checked before every cell and between legs).
- Models (pinned): `SiddhJagani/Qwen3.8-2B-mlx-4Bit`
  `0867d98bfb174b042d88461c0e7c97b86b34b381`;
  `mlx-community/Qwen1.5-MoE-A2.7B-Chat-4bit`
  `cf116003d120c4216cf008eba169f98b95bdf3ee`.
- Prompts: 28 and 115 templated natural-language records joined by newlines
  (464 and 1974 tokens under the Qwen3.8 tokenizer, 445 and 1868 under the
  Qwen1.5 tokenizer), chat template applied.
- Per-leg rows and summaries: `artifacts/wFY/20261212T0138Z-g13c-m1max14/` in
  the private research notebook (not published).
