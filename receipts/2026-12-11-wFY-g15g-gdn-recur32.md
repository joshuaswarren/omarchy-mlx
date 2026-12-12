# wFY: G15G (Apple M3) recur32 modes 1 and 2 stay opt-in — about 4% faster prefill, not token-safe

## Claim

Maskless GDN prefill recur32 is 3.5% to 4.2% faster in prefill on G15G
(`m3air`, "Apple M3 (G15G C0)", 10 GPU cores) and is **not admitted**: on the
same wheel and box each mode changes some model's 64-token greedy digest at
a 464-token prompt.

| mode | Qwen3.8-2B-4bit | Qwen3.5-2B-4bit |
|---|---|---|
| default (chunked scan) | `4efca91c` @464, `bb824943` @1974 | `0f8e3e5f` @464, `696c8983` @1974 |
| 1 | `b466b749` @464 (**moves**), equal @1974 | `2ee64bb2` @464 (**moves**), not run @1974 |
| 2 | equal @464 and @1974 | `0c7fa036` @464 (**moves**), equal @1974 |

Token parity ranks above prefill, so neither mode becomes the default. The
gate in `device.h` is unchanged; only its G15G comment is rewritten to carry
this record instead of the earlier one-line exclusion.

This PR started as an admission of mode 2 (it keeps Qwen3.8-2B's digest on
every prompt tried) and was converted to this record when the review asked
for the standing arithmetic-prompt parity probe and a second model: the
second model moves.

## Numbers — speed

### Wheel against wheel (first run, 8 measured legs per cell, 4 per arm)

Arm A = unmodified main `4b782fd`, arm B = the same source with the G15G
mode-2 clause added to `gdn_recur32_default_mode`.

| prompt tokens | prefill tok/s A -> B | delta | every B leg above every A leg |
|---|---|---|---|
| 464 | 246.85 -> 257.11 | +4.15% | yes |
| 1974 | 258.63 -> 268.79 | +3.93% | yes |

Decode is unchanged (+0.10% / -0.08%). Greedy ids identical on all 8 legs.

### By env on one wheel (first run, `MLX_OMARCHY_GDN_RECUR32` against unset)

| mode | 464 tokens | 1974 tokens |
|---|---|---|
| 1 | +3.49% (digest `b466b749`, differs) | +3.64% (digest equal) |
| 2 | +3.99% (digest equal) | +3.90% (digest equal) |

### Parity run (second run, 2 pairs, 4 legs per cell, wheel `a439cf4f8`)

Mode 2 against the default: +4.34% @464, +4.00% @1974 (Qwen3.8-2B);
+3.91% @464, +4.10% @1974 (Qwen3.5-2B); +3.80% and +3.57% on the two
arithmetic drills (mode 2 and mode 1). The arithmetic drill cell for mode 2
has a power-state dip in its first pair (178.7 and 173.1 against 259.5 and
268.2 tok/s in its second), so its median is not a speed figure.

## Numbers — parity, the probe the review asked for

64 generated tokens, greedy, fresh process per leg, 2 pairs (4 legs) per
cell on wheel `a439cf4f8`. Every leg of a cell agrees with the other legs of
its arm; "moves" means arm B's digest differs from arm A's on every leg.

| cell | model | prompt (tokens) | A -> B | digest |
|---|---|---|---|---|
| arith2048_m2 | Qwen3.8-2B | arithmetic drill 1 (2007; 2017 with template) | default -> mode 2 | `ca6c9714` on all 4 legs, equal |
| arith2048_m1 | Qwen3.8-2B | arithmetic drill 1 | default -> mode 1 | `ca6c9714` on all 4 legs, equal |
| arith2_2048_m2 | Qwen3.8-2B | arithmetic drill 2 (2009; 2019 with template) | default -> mode 2 | `e381a034` on all 4 legs, equal |
| arith2_2048_m1 | Qwen3.8-2B | arithmetic drill 2 | default -> mode 1 | `e381a034` on all 4 legs, equal |
| my512_m2 | Qwen3.8-2B | natural language, 464 | default -> mode 2 | `4efca91c`, equal |
| my2048_m2 | Qwen3.8-2B | natural language, 1974 | default -> mode 2 | `bb824943`, equal |
| my512_m1vsm2 | Qwen3.8-2B | natural language, 464 | mode 1 -> mode 2 | `b466b749` -> `4efca91c`, **moves** |
| q35_512_m2 | Qwen3.5-2B | natural language, 464 | default -> mode 2 | `0f8e3e5f` -> `0c7fa036`, **moves** |
| q35_512_m1 | Qwen3.5-2B | natural language, 464 | default -> mode 1 | `0f8e3e5f` -> `2ee64bb2`, **moves** |
| q35_2048_m2 | Qwen3.5-2B | natural language, 1974 | default -> mode 2 | `696c8983`, equal |

### What this does and does not reproduce

- The probe that excluded G15G in #2169 is an arithmetic prompt of about
  2048 tokens with a 64-token digest. **Its exact text was not available**:
  no lab Mac within reach still holds the audit kit's prompt files
  (`/root/omx` on `m3air` held only this lane's directory). The two drills
  above were generated with the model's tokenizer (`genarith.py`, fixed
  seeds 20261211 and 2; question-answer lines of three operations each;
  sha256 `13464709af4d1d2d` and `2f88ba0c195d60fe`). On both, modes 1 and 2
  keep Qwen3.8-2B's digest on main `a439cf4f8` and Mesa
  `26.3.0_devel.20261208.236031.78d870ebcc3`. That is evidence the audit's
  divergence does not follow from "arithmetic" or "about 2048 tokens"; it is
  not a rerun of the audit's prompt, and it does not explain the audit's
  result (different wheel `405a8ae` + diagnostics build, different day).
- "pf512 / pf2048" in this receipt are this lane's two natural-language
  prompts (464 and 1974 tokens). "pp512 / pp2048" in the audit are the
  audit kit's own prompts. They are different probe sets. `4efca91cfe606e7b`
  is the digest of this lane's 464-token prompt under the default and mode 2;
  `b466b7494de17dbc` is the same prompt under mode 1.
- Modes 1 and 2 differ only on prefill calls with 2 <= T < 64 tokens
  (`gdn_recur32_min_t` is 64 or 2; every longer call takes the same kernel).
  This mlx-lm processes a prompt in auto-sized steps
  (`_omarchy_prefill_step` in `generate.py`), so a short tail step is where
  the two modes can part. That fits the table: they differ at 464 tokens and
  agree at 1974 and on both drills. The step sizes actually used were not
  captured.

## Not measured

- The audit kit's own arithmetic prompt (text unavailable; see above).
- Qwen3.5-2B under mode 1 at 1974 tokens; any Qwen3.5-9B (the box has 15 GB
  of RAM and a device heap of about 5.4 GB); masked prefill.
- Where in the 64 tokens the moved digests first differ.

## Next lane

1. To close the #2169 probe exactly: get the audit kit's prompt files from
   the lane that wrote them and rerun `arith` at 2048 tokens for modes 1 and
   2 on current main.
2. A part-wide default needs a mode that keeps the digest on both models at
   short prompts. Neither mode does on G15G today.

## Provenance

- First run: wheels `mlx_omarchy-0.32.4.dev202612120330+4b782fd` (A, sha256
  `776ef002c81905de8d7e48646e1b62768ddabcb74e76301c2d2d4ff82acb7270`) and
  `...dev202612120409+2cffa5c` (B, A plus the clause; `device.h` sha256
  `659a87210e8f2362adbb5918a33d4abbef0c1b930d8bbf371d9ed45bd14437ae`),
  built by `scripts/build-wheel.sh` on jwm1; `libmlx.so` and `core.so`
  sha256 equal across the legs of each cell.
- Parity run: `mlx_omarchy-0.32.4.dev202612120522+a439cf4`, sha256
  `3781fa22ee0bb53c8c87eaf44b93f1c242756e0132a7964e70ed04bb6cd6cdb4`,
  unmodified main `a439cf4f8dc655afe3ff88e78359204ce8de8634`, checked again on
  the Mac after download.
- Harness: `wfy_abba.py` over `scripts/bench_decode.py`, `mlx-lm 0.31.3` with
  the vendored patches, `transformers 5.16.1`; a foreign-bench check before
  and after every leg (0 on every leg of every cell).
- Box: kernel `7.3.0-11-1-ARCH`, mesa-aurora
  `26.3.0_devel.20261208.236031.78d870ebcc3`, 15 GB RAM. First run: boot
  `d056aa63`, 21:26-22:41 CST. Parity run: a different boot (uptime 1 min at
  01:57 CST), 01:57-02:18 CST.
- Models (pinned): `SiddhJagani/Qwen3.8-2B-mlx-4Bit`
  `0867d98bfb174b042d88461c0e7c97b86b34b381`;
  `mlx-community/Qwen3.5-2B-4bit`
  `674aaa7240b91e8012fcad5d791b7dfe5ba90207`.
- Per-leg rows, summaries and both drills: `artifacts/wFY/20261212T0325Z-g15g-m3air/`
  and `artifacts/wFY/20261212T0757Z-g15g-parity-m3air/` in the private
  research notebook (not published).
