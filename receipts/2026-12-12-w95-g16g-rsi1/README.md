# G16G (base M4, J604) RSI-1 sweep — GREEDY_WORD de-admission; recur32 + batch_work re-verified

2026-12-12, omp-lab-local:w95 (devin/swe-2). RSI-1 dispatch (Main 01:17 CST):
GREEDY_WORD / recur32 / batch_work (prefill, decode, moe_q4) cells on
m4base14, 4-pair warm interleaved ABBA, bit-exact greedy parity required.

## Provenance
- Host: MacBook Pro 14-inch M4 (J604), GPU `Apple M4 (G16G B0)`, 14 GB unified.
- Kernel 7.3.0-11-1-ARCH; Borealis Mesa `78d870ebcc`; Vulkan api 1.4.x.
- Wheel `mlx_omarchy 0.32.4.dev202612120152+f7c556d` (Dec-12 main), mlx-lm 0.31.4.dev.
- Model `SiddhJagani/Qwen3.8-2B-mlx-4Bit`; harness `/root/calib/abba.py` +
  `run_leg.py` (4-pair ABBA, warm, `--prompt-id hist`), legs under systemd-run.

## Cells (2B-4bit, 4-pair ABBA, medians)

| cell | env_b | pp A->B | gen A->B | ids_sha |
|---|---|---|---|---|
| gw0 | `GREEDY_WORD=0` | 682.4->681.6 | **92.25->95.68 (+3.8%)** | `1e385cade3627c34` both |
| recur0_512 | `GDN_RECUR32=0` | **681.9->657.0 (mode1 +3.8%)** | 91.66->91.80 | `1e385cade3627c34` both |
| recur0_1035 | `GDN_RECUR32=0` | **717.4->683.0 (mode1 +5.0%)** | 90.88->90.68 | `f7efd662aaa5787c` both |
| bw15k | `BATCH_WORK=15000` | 681.4->681.8 | 91.59->91.44 | identical |
| bw30k | `BATCH_WORK=30000` | 681.8->681.1 | 91.65->91.85 | identical |
| bw100k | `BATCH_WORK=100000` | 681.3->667.6 (-2.0%) | 91.57->90.12 (-1.6%) | identical |
| moeq4_{20,80,150}k | Qwen1.5-MoE | OOM — A2.7B-4bit weights ~7.6 GB vs this box's GPU heap | — | — |

### gw0 confirm cell (second shape, pf256/gen128)

A (default, word route): gen med 90.95, B (`GREEDY_WORD=0`): gen med 93.93
→ **+3.3% decode**, 0/8 leg overlap, ids_sha `223a85a0884a9a42` both arms.

## Findings

1. **GREEDY_WORD inverts on G16G**: the #1448 word-route admission now
   loses to the staged path by +3.8%/+3.3% decode, bit-exact at both
   shapes. De-admit: G16G leaves `greedy_word_over_staged_part`
   (env lever unchanged — `MLX_OMARCHY_GREEDY_WORD=1` still reaches it).
2. **recur32 mode 1 re-verified at pf1035**: +3.8%/+5.0% pp, digests
   identical at both lengths on +f7c556d — the Dec-11-wheel pf1035
   divergence previously seen on this box (Borealis 78d870ebcc) does not
   reproduce on the Dec-12 wheel; the admission stands clean.
3. **batch_work row confirmed optimal**: uniform doses 15000/30000 flat
   (±0.3%), 100000 regresses (-2.0% pp / -1.6% gen) — the calibrated
   `{60000 decode, 15000 prefill, 0, 40000 moe_q4}` row stays.
4. **moe_q4 unreachable here**: Qwen1.5-MoE-A2.7B-Chat-4bit OOMs at
   vkAllocateMemory (~7.6 GB active); needs a larger-RAM G16G host or a
   smaller MoE. Field stays at its measured 40000.

## Change

`device.h`: drop `G16G` from `greedy_word_over_staged_part` + comment the
de-admission. `test_capability_simulation.cpp`: TEST_CASE "G16G stays off
the greedy-word QMM route" (default off, env lever live both directions,
G16S/G17S siblings keep their admissions).

Author-Model: devin/swe-2
