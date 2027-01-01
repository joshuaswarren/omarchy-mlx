# How close to macOS

Back to the [README](../README.md).

A cross-Mac 2B/4B decode leaderboard (every Mac's latest paired card rows,
ranked by Linux/macOS ratio) lives in [decode-leaderboard.md](decode-leaderboard.md).

Same MacBook Pro (M1 Max, 64 GB), same models, same prompts, MLX on both sides with the same mlx-lm (0.32.0), measured 2026-10-09 to 2026-10-11. The Linux column runs the mlx-lm patches the installer applies. Where macOS is shown, the percentage is Linux as a share of macOS: 100% means equal, higher is faster on Linux.

- Decode: median tokens per second over 10 greedy generations of 64 tokens (prompt processing excluded).
- Prefill: median tokens per second over 5 runs of one 512-token prompt.
- llama.cpp rows: `llama-bench` pp512 and tg128 (5 repetitions), Vulkan on Linux against Metal on macOS, same llama.cpp commit.
- All models are 4-bit (MLX) or Q4_K_M (GGUF). A model that does not fit in memory is listed as skipped, not shrunk. A model that fails to run on Linux counts as 0%.

How we measure. The target is a quiet machine. A run that started with a load average above 0.5 or with a busy ANE is marked, and its numbers may be low. A cell with repeat runs lists them. A spread is the maximum minus the minimum, divided by the median. The tables below name the driver they used, or say that it was not recorded. Rows on the newer driver, Mesa git `69bde15340`, are in their own section at the end. Every decode row names its CPU governor. Rows measured before 2026-10-11 22:36Z did not record it. They ran under the kernel default, schedutil, with the power profile balanced. Read a decode row that names no governor as "not recorded (schedutil default)". Rows under schedutil and rows under performance are not compared with each other. They are never in one table without a governor column.

Noise. Prefill is steady. Its spread over repeat runs is 0.0 to 3.0% on the M1 chips and 0.2 to 0.5% on the M2 Max, except Qwen3.8-27B (4.6%) and gemma-4-31B (11.5%) on the M2 Max. Decode is not steady across hours on the M1 chips. On the 16-inch M1 Max, gemma-4-26B-A4B decode ranged from 10.17 to 12.96 tokens per second over 18 runs (23.9%). On the 13-inch M1, gemma-4-E4B ranged from 8.85 to 13.64 over 10 runs (53.9%) and Qwen3.5-9B from 6.93 to 12.51 over 5 runs on one boot (44.8%). On the 14-inch M2 Max, gemma-4-26B-A4B ranged by 7.4% over 14 runs and Qwen3.6-35B-A3B, Qwen3-Coder-30B-A3B, Ornith-1.5-35B-A3B and Qwen3.8-27B by 0.9 to 2.0%. gemma-4-31B ranged by 12.0% and is marked noisy. Inside an interleaved block, where two drivers alternate within minutes, the control spread was 0.0 to 3.4% in seven of eight blocks and 11.1% in one. Only the blocks in the last section were interleaved. Every other row in this document is a single run, or a median of repeats taken at one time, with no paired control.

Prefill on the mixture-of-experts models rose after PR #81 landed on main. It is not in v0.7.32. gemma-4-26B-A4B went from 29.9 to 116.50 tokens per second (3.9 times) and Qwen3.6-35B-A3B from 39.4 to 116.37 (2.95 times). On the same Linux GPU, llama.cpp is now 2.3 times faster than MLX at gemma-4-26B-A4B prefill. It was 8.9 times. gemma-4-E4B stalled a GPU submit on the v0.7.32 wheel. On main it runs, after fix #75, at 30.5 tokens per second on decode and 366.5 on prefill. gpt-oss-20b runs since the attention-sinks kernel landed. It reaches only 2.2 tokens per second decode and 1.9 prefill. A 512-token prompt takes about 4.5 minutes, so that row used 3 decode samples of 16 tokens and 2 prefill runs instead of 10 of 64 and 5. The macOS runs shared the machine with background services (load 1.3-1.9). Downloads ran before the timed rows. Both can only lower the macOS numbers.

## Results on the M1 Max with 64 GB of memory

Driver: the two mixture-of-experts rows and the gemma-4-E4B row used the private Honeykrisp ICD at Mesa git `6543eeb7df7`. For the other rows the driver build was not recorded.

MLX 4-bit through the installer's mlx-lm patches, tokens per second. A cell shows Linux, or Linux / macOS and the percentage where macOS is shown:

| Model | Decode | Prefill 512 |
|---|---|---|
| Qwen3.8-27B (dense 27B) | 13.5 | 87.4 |
| gemma-4-26B-A4B (MoE, 4B active) | 12.61 (was 10.0) | 116.50 (was 29.9) |
| gemma-4-31B (dense 31B) | 7.3 | 62.4 |
| Qwen3.5-9B (dense 9B, gated-delta) | 37.1 / 59.4 = **62%** | 299.4 / 339.0 = **88%** |
| Qwen3.6-35B-A3B (MoE, 3B active) | 13.62 (was 13.4) | 116.37 (was 39.4) |
| gemma-4-E4B (dense 4B) | 30.5 | 366.5 |
| gpt-oss-20b (MoE, attention sinks) | 2.2 | 1.9 |

macOS shares are printed only where both sides produce identical tokens.

The two mixture-of-experts rows with "was" values were re-measured on 2026-10-10 on main at `e57cb301` (development wheel `0.32.4.dev202610102357+e57cb301`, PR #81 included), with the Honeykrisp driver from the private ICD directory at Mesa git `6543eeb7df7`, which the scoring script selects with `VK_ICD_FILENAMES`. The "was" values are the 2026-10-09 measurements; they ran on wheel `0.32.4.dev202610090923+a48b7cc5`, before PR #81, and their driver was not recorded, so the PR #81 effect is the before and after difference, not an isolated test. The output digests did not change (276e9fba and 6666c20f). The gemma-4-26B-A4B run started with a load average of 0.22. The Qwen3.6-35B-A3B cells are the mean of two runs: 13.75 and 13.48 decode, 117.52 and 115.22 prefill. The second run used the Edge0 repository, which holds the same weights and gave the same output digest. Those runs started with load averages of 1.11 and 0.98, so the numbers may be low. The other rows are unchanged.

The gemma-4-E4B Linux cells ran on main at `e57cb301` (development wheel `0.32.4.dev202610102357+e57cb301`), not on v0.7.32, which still stalls on this model. They are the mean of three runs: decode 30.52, 30.45 and 30.44, prefill 366.67, 366.08 and 366.66. The driver is the private Honeykrisp ICD at Mesa git `6543eeb7df7`, selected with `VK_ICD_FILENAMES`, on the plain kernel. The runs started with load averages of 0.91, 1.37 and 1.22, above the 0.5 target, with the ANE idle. The Qwen3.5-9B macOS cells are the earlier sealed runs on the same machine (decode median of 10, prefill median of 5). The Linux output digest (118c7586) is the same in all three runs and differs from the macOS digest (491eb46b), so the two sides produced different tokens. The same holds on the 13-inch M1.

llama.cpp Q4_K_M, Vulkan on Linux against Metal on macOS (same llama.cpp commit), Linux / macOS:

| Model | Decode tg128 | Prefill pp512 |
|---|---|---|
| Qwen3.8-27B | 6.3 / 12.3 = 51% | 53.8 / 131.2 = 41% |
| gemma-4-26B-A4B | 26.0 / 62.7 = 41% | 265.3 / 882.8 = 30% |
| gemma-4-31B | 6.5 / 11.5 = 56% | 42.4 / 112.8 = 38% |
| Qwen3.5-9B | 19.8 / 40.5 = 49% | 171.1 / 476.3 = 36% |
| Qwen3.6-35B-A3B | 29.06 Linux, macOS not measured | 255.44 Linux, macOS not measured |
| gemma-4-E4B | 18.5 / 59.1 = 31% | 303.5 / 821.1 = 37% |

The Qwen3.6-35B-A3B llama.cpp cells are Linux only, so they have no percent. They are means of 5 repetitions, measured on 2026-10-09 (decode 29.06 with a standard deviation of 0.63, prefill 255.44 with 1.68), with the Q4_K_M unsloth GGUF on Vulkan at llama.cpp commit `65840ed`. The scoring lane reports that the kernel was the plain one. The run started with a load average of 0.99, above the 0.5 target. The raw file is `receipts/2026-10-09-linux-vs-macos/llamacpp/linux-llama-gguf-qwen36-35b-a3b.json`. The macOS run needs a macOS window on the 16-inch M1 Max.

A later change to the tiled expert kernel (PR #110) measured 1.73 to 1.74 times faster on that kernel alone (M1 Max, gemma-4-26B-A4B, 512-token prompt, two runs). Prefill for the whole model has not been re-measured.

## Models added on 2026-10-11

Models added on 2026-10-11, Linux only. No macOS run exists for them yet, so there is no percent of macOS. MLX 4-bit, the same harness as above. The driver is the private ICD at Mesa git `6543eeb7df7`, selected with `VK_ICD_FILENAMES` by the scoring script, on both machines. A run that started with a load average above 0.5 or with the ANE busy is marked, and its numbers may be low.

| Model | Chip | MLX decode | MLX prefill 512 | llama.cpp Q4_K_M decode / prefill | Wheel | Start of run |
|---|---|---|---|---|---|---|
| Llama-3.1-8B | 13-inch M1 | 11.48 | 99.57 | 8.87 / 50.10 (MLX 1.29 and 1.99 times) | `0.32.4.dev202610101808+158fee60` | MLX load 0.42; llama.cpp load 0.67, ANE busy |
| Qwen2.5-7B-Instruct | 13-inch M1 | 14.26 | 105.61 | 9.53 / 53.08 (MLX 1.50 and 1.99 times) | `0.32.4.dev202610101808+158fee60` | load 0.70 for both runs (marked) |
| Llama-3.2-3B-Instruct | 13-inch M1 | 21.52 | 227.20 | 19.47 / 121.96 (MLX 1.11 and 1.86 times) | `0.32.4.dev202610101808+158fee60` | MLX load 0.82; llama.cpp load 0.71 (marked) |
| Qwen3-4B-Instruct-2507 | 13-inch M1 | 21.98 | 185.35 | 15.49 / 89.32 (MLX 1.42 and 2.08 times) | `0.32.4.dev202610101808+158fee60` | MLX load 0.97; llama.cpp load 1.07 (marked) |
| Mellum2-12B-A2.5B (MoE) | 13-inch M1 | 4.83 | 41.21 | no result: llama.cpp could not allocate its compute buffers on 16 GB | `0.32.4.dev202610102357+e57cb301` | load 0.16 |
| Qwen3-Coder-30B-A3B (MoE) | 16-inch M1 Max | 11.69 | 102.37 | not measured | `0.32.4.dev202610102357+e57cb301` | load 0.95 (marked) |
| Ornith-1.5-35B-A3B (MoE, OptiQ 4-bit repository) | 16-inch M1 Max | 8.48 | 35.99 | not measured | `0.32.4.dev202610102357+e57cb301` | load 0.93, ANE busy (marked) |

Mellum2-12B-A2.5B on the same 13-inch M1, before and after. On the `158fee60` wheel it measured 4.84 decode and 8.05 prefill. On `e57cb301` it measured 4.83 and 41.21. Prefill is 5.1 times faster and decode is unchanged. The output digest (326cf5bd) is the same in both. This is not an isolated test of PR #81. The wheels differ by more than that PR, and each side is one run. The before run started with a load average of 0.50 and the ANE busy. The after run started at 0.16 with the ANE idle.

## Results on the M2 Max with 94 GB of memory

Driver: the private Honeykrisp ICD at Mesa git `6543eeb7df7`, with main at `e57cb301`.

MLX 4-bit on the 14-inch M2 Max (94 GB), Linux only, measured 2026-10-11. No macOS run exists for this chip in the table, so there is no percent of macOS. Tokens per second, decode / prefill 512, with llama.cpp Q4_K_M on Vulkan (tg128 / pp512) from the same machine where it ran:

| Model | MLX decode / prefill | llama.cpp decode / prefill | MLX against llama.cpp |
|---|---|---|---|
| Qwen3.8-27B (dense) | 14.72 / 105.04 | 6.94 / 66.80 | 2.12 and 1.57 times |
| gemma-4-31B (dense) | 8.79 / 77.81 | 7.38 / 56.13 | 1.19 and 1.39 times |
| Qwen3.5-9B (dense) | 38.80 / 441.43 | 22.32 / 219.05 (see the note) | 1.74 and 2.02 times |
| gemma-4-26B-A4B (MoE) | 10.57 / 147.80 | 29.43 / 321.56 | 0.36 and 0.46 times |
| Qwen3.6-35B-A3B (MoE) | 12.87 / 143.62 | 29.13 / 305.79 | 0.44 and 0.47 times |
| Qwen3-Coder-30B-A3B (MoE) | 11.68 / 132.01 | 34.84 / 299.80 | 0.34 and 0.44 times |
| Ornith-1.5-35B-A3B (MoE) | 8.43 / 60.95 | 28.14 / 289.57 | 0.30 and 0.21 times |

These rows ran on main at `e57cb301` (development wheel `0.32.4.dev202610102357+e57cb301`). The driver is the private Honeykrisp ICD at Mesa git `6543eeb7df7`, selected with `VK_ICD_FILENAMES` by the scoring script. The kernel ran with the compute-preemption option on (`asahi.debug_flags=281474976710656`), which this chip needs to avoid a GPU wedge. On the M2 the scoring lane compared the old debug flag and the new `compute_preempt=1` parameter with a stock boot on the same machine and wheel (gemma-4-26B-A4B decode, tokens per second: stock 10.47, mean of 3 runs with a 3.5% spread; debug flag 10.57, 2 runs; `compute_preempt=1` 10.34, mean of 2 runs). None of the differences is larger than the run spread. The `compute_preempt=1` parameter ran on a separate test kernel and is not merged upstream; the rows above ran with the debug flag. That is one chip, one model and a few runs, and it was not re-measured for this table. The M1 Max and 13-inch M1 rows in this section ran on the stock kernel without that option. The runs of 2026-10-11 logged 0 GPU timeouts and 0 out-of-memory kills.

Every run started with a load average between 0.72 and 1.21, above the 0.5 target, so the numbers may be low. The ANE was busy at the start of the Qwen3.8-27B, gemma-4-31B, Qwen3-Coder and Ornith MLX runs and of every llama.cpp run except Qwen3.5-9B, whose log has no ANE field. The Qwen3.5-9B, gemma-4-26B-A4B and Qwen3.6-35B-A3B MLX runs started with the ANE idle. Each cell is one run. The Qwen3.5-9B llama.cpp cell was measured on 2026-10-10 on the plain kernel, before the preemption option, with the same private ICD. The scoring lane reports the kernel. The output digests of gemma-4-26B-A4B, Qwen3.6-35B-A3B, Qwen3-Coder and Ornith equal those of the M1 Max runs above. The Qwen3.5-9B digest (80274aa7) equals the one on the 13-inch M1. The Qwen3.8-27B (70867ed5) and gemma-4-31B (57be531a) digests equal those in the 2026-10-09 M1 Max and M2 Max receipts.

## Results on a base M1 (13-inch, 16 GB)

The same measurement on a base M1 (13-inch, 16 GB, macOS 27.0), for the models that fit. A cell shows Linux, or Linux / macOS and the percentage where macOS is shown. The Linux cells were measured on 2026-10-10; the Qwen3.5-9B macOS references are earlier sealed runs:

| Model | Decode | Prefill 512 |
|---|---|---|
| Qwen3.8-2B (MLX) | 45.6 | 428.2 |
| Qwen3.5-9B (MLX) | 12.4 / 12.9 = 96% | 97.1 / 85.9 = 113% |
| gemma-4-E4B (MLX) | 10.46 (main at `e57cb301`; the v0.7.32 wheel still stalls on this model) | 114.31 (same run) |

| llama.cpp Q4_K_M (Vulkan / Metal) | Decode tg128 | Prefill pp512 |
|---|---|---|
| Qwen3.5-9B | 7.55 / 10.85 = 70% | 48.3 / 115.0 = 42% |
| gemma-4-E4B | 10.9 / 18.4 = 59% | 83.3 / 208.6 = 40% |

On the base M1 the Linux MLX prefill is faster than macOS for Qwen3.5-9B, and its decode is about 4% behind (4.2%). The Linux numbers are from the development wheel `0.32.4.dev202610101808+158fee60`. Its default route on the base M1 produces the same greedy tokens as macOS for Qwen3.5-9B (identical output digest over the 10 test generations). The macOS values are the median of three runs for Qwen3.5-9B. The Linux Qwen3.8-2B values are the median of 3 decode cells and 2 prefill cells.

gemma-4-E4B runs on main since the rope-frequency fix (#75). That fix is not in v0.7.32. On main at `e57cb301` it measured 10.46 decode and 114.31 prefill 512. That run used the private ICD at Mesa git `6543eeb7df7` and started with a load average of 0.90 and the ANE busy. An earlier run on the `158fee60` development wheel gave 10.47 and 113.6. Its greedy output digest (118c7586) differs from macOS (491eb46b), so no macOS share is printed.

Driver for the base M1 rows: the Honeykrisp driver from the packaged `omarchy-mlx-vulkan` 0.7.28-2 (Mesa git e7631595df), selected with no override. The system Mesa 26.2.4-1 stays installed. The newer rows on this chip (gemma-4-E4B on main and the models added on 2026-10-11) used the private ICD at Mesa git `6543eeb7df7` instead, as stated for each. For the M1 Max tables above the driver build was not recorded, except for the two MoE rows re-measured on 2026-10-10 and the gemma-4-E4B row measured on 2026-10-11. Rows on the newer driver are in the last section.

Rows are re-measured as the lab scoreboard runs; the lowest ratios are the next kernel targets. Scripts, raw JSON per model and the full table: `receipts/2026-10-09-linux-vs-macos/`.

## Results on the M1 Pro, M2, M4 Pro and A18 Pro

Linux only, measured 2026-11-13 with the v0.7.41 release wheel on Fedora 44/45, Linux 7.3 and aurora's Mesa 26.3.0-devel Borealis driver (system ICD). Same `score_bench.py` and prompts as the tables above: decode is the median of 10 greedy generations of 64 tokens, prefill the median of 5 runs of one 512-token prompt. The CPU governor was schedutil and the submission budget the release default (5000 on these boards). Tokens per second:

| Machine | Qwen3.8-2B decode | Qwen3.8-2B prefill 512 | Qwen3-4B-Instruct-2507 decode | Qwen3-4B-Instruct-2507 prefill 512 |
|---|---:|---:|---:|---:|
| MacBook Pro 16-inch, M1 Pro, 16-core GPU, 16 GB | 61.63 | 279.96 | 31.55 | 133.89 |
| MacBook Air 13-inch, M2, 8-core GPU, 8 GB | 38.69 | 168.38 | 19.44 | 78.75 |
| MacBook Pro 16-inch, M4 Pro, 20-core GPU, 24 GB | 105.55 | 512.57 | 49.27 | 239.57 |
| MacBook Neo, A18 Pro, 5-core GPU, 8 GB | 33.29 | 108.78 | 13.50 | 44.14 |

The MacBook Neo is passively cooled. Its SoC read 96 C before the Qwen3-4B run, and its Qwen3.8-2B decode samples range from 30.8 to 37.8. Raw JSON and the stack of each machine: `receipts/2026-11-13-m1pro-m2-m4pro-a18pro-linux/`.

## Results on the M3 Pro

Linux only, measured 2026-11-21 with the v0.7.49 release wheel on Omarchy (Arch Linux ARM), Linux 7.2.11 (`linux-aurora`) and aurora's Mesa 26.3.0-devel Borealis driver, git `a196911147` (system ICD). Same `score_bench.py`, prompts and counts as the section above. The CPU governor was schedutil, the load average 0.38 and 0.43 at the start of the two runs, and the submission budget the release default (5000). Tokens per second:

| Machine | Qwen3.8-2B decode | Qwen3.8-2B prefill 512 | Qwen3-4B-Instruct-2507 decode | Qwen3-4B-Instruct-2507 prefill 512 |
|---|---:|---:|---:|---:|
| MacBook Pro 14-inch, M3 Pro, 14-core GPU, 18 GB | 76.14 | 370.49 | 43.94 | 195.29 |

Raw JSON, model revisions and the stack: `receipts/2026-11-21-m3-pro-g15s-linux/`.

## Results on the M6 mini (G18G)

Linux only, first receipt on this machine, measured 2026-11-22 through the idle-guard (m6 GPU ticket `3d8aec7c`) on the installed release wheel `mlx_omarchy-0.32.4.dev202611181701+83cf322` (0.7.47 series) in `/usr/lib/omarchy-mlx/venv`, Omarchy Linux, kernel 7.1.12-aurora-m6usb-ARCH, CPU governor performance. Same `score_bench.py`, prompts and counts as the section above. The GPU driver is a local Vulkan ICD build, sha256 `ee5fbac9500bfbf71c09a0d20153e9cad66712a0a2337580b85de2bac4fb2b6d`, with the mesa git sha for that build not recorded; the kernel module sha256 is `3f192f53ea1fc1b6784283d91fd07b78dc343464632d08d458783fbe8f9fbc46`. Tokens per second:

| Machine | Qwen3.8-2B decode | Qwen3.8-2B prefill 512 | Qwen3-4B-Instruct-2507 decode | Qwen3-4B-Instruct-2507 prefill 512 |
|---|---:|---:|---:|---:|
| Mac mini, M6 (G18G, j873g), 12-core CPU, 31 GB | 7.087 | 196.656 | 5.230 | 74.922 |

Decode stdev 0.038 (2B) and 0.031 (4B); prefill stdev 4.9 (2B) and 0.3 (4B). The G18G driver is early: these rows are not comparable with the Borealis-driver rows above, and this run used the performance governor against the M3 Pro row's schedutil. Raw JSON and provenance: `receipts/2026-11-22-m6-mini-g18g-linux/`.

## Rows on the newer driver

These rows ran on the newer patched driver, Mesa git `69bde15340` (the installed package library), measured on 2026-10-11. The wheel is main at `e57cb301` for every row. The reference is the private ICD at Mesa git `6543eeb7df7`, called v3 below. Nothing in this section compares with macOS.

Every run in the single-run tables below started with a load average between 0.98 and 1.68, above the 0.5 target, so its numbers may be low. The interleaved blocks list no start loads. The M2 Max rows ran with the compute-preemption option on.

On the 14-inch M2 Max the newer driver raises decode by 8.5 to 15.9% in four blocks. Prefill moves by 0.3 to 1.0%. On the 16-inch M1 Max it raises gemma-4-26B-A4B decode by 1.7 to 2.9% and leaves prefill flat. On the 13-inch M1 it raises gemma-4-E4B decode by 1.4% and moves prefill by 0.4% down. The percentages come from the ratios in the table. Only within-block ratios are comparable.

### Interleaved blocks

In a block the two drivers alternate, three runs each, within minutes. This is the only kind of row here with a paired control. Ratios are newer driver over v3, from the medians.

| Chip | Model | v3 decode | Newer driver decode | Decode ratio | Prefill ratio | Control spread |
|---|---|---|---|---|---|---|
| 14-inch M2 Max | gemma-4-26B-A4B | 10.90, 10.90, 10.90 | 12.22, 12.20, 12.08 | 1.119 | 1.010 | 0.0% |
| 14-inch M2 Max | Qwen3.6-35B-A3B | 13.09, 13.09, 13.07 | 14.55, 14.54, 14.55 | 1.112 | 1.007 | 0.2% |
| 14-inch M2 Max | Qwen3-Coder-30B-A3B | 11.92, 11.91, 11.88 | 12.92, 12.94, 12.92 | 1.085 | 1.003 | 0.3% |
| 14-inch M2 Max | Ornith-1.5-35B-A3B | 8.57, 8.57, 8.57 | 9.92, 9.93, 9.93 | 1.159 | 1.006 | 0.0% |
| 14-inch M2 Max | gemma-4-31B | 8.12, 9.10, 9.13 | 9.57, 9.54, 8.71 | 1.048 | 1.020 | 11.1% |
| 16-inch M1 Max | gemma-4-26B-A4B | 11.68, 11.69, 11.70 | 11.99, 11.89, 11.89 | 1.017 | 1.001 | 0.2% |
| 16-inch M1 Max | gemma-4-26B-A4B | 11.92, 11.84, 11.52 | 11.94, 12.18, 12.49 | 1.029 | 1.001 | 3.4% |
| 13-inch M1 | gemma-4-E4B | 8.86, 8.85, 8.87 | 9.02, 8.98, 8.97 | 1.014 | 0.996 | 0.2% |

The gemma-4-31B block is noisy. No gain or loss is claimed from it, and a re-run is queued. In the second 16-inch M1 Max block the newer driver rises across the rounds and the control stays within 3.4%. Read it as +1.7 to +2.9%. In the 13-inch M1 block the ANE filler was on in 5 of the 6 runs.

### 14-inch M2 Max, single runs

Each row is one run on the newer driver against the v3 median of the retained runs on the same wheel. When the v3 spread is wide, the ratio says little. The blocks above replace these rows for gemma-4-26B-A4B, Qwen3.6-35B-A3B, Qwen3-Coder-30B-A3B and Ornith-1.5-35B-A3B. gemma-4-31B has no valid block yet.

| Model | Newer driver decode / prefill 512 | v3 median decode / prefill (runs, decode spread) | Decode ratio | Prefill ratio | Start load |
|---|---|---|---|---|---|
| Qwen3.8-27B | 15.0 / 106.16 | 14.84 / 106.4 (6, 0.9%) | 1.011 | 0.998 | 1.06 |
| gemma-4-31B | 9.6 / 77.23 | 9.10 / 77.8 (9, 12.0%) | 1.055 | 0.993 | 1.06 |
| Qwen3.5-9B | 40.3 / 450.9 | 38.80 / 441.4 (1) | 1.039 | 1.021 | 1.68 |
| gemma-4-26B-A4B | 12.04 / 149.81 | 10.59 / 147.9 (14, 7.4%) | 1.137 | 1.013 | 1.05 |
| Qwen3.6-35B-A3B | 14.56 / 144.87 | 13.07 / 144.0 (9, 1.8%) | 1.114 | 1.006 | 0.98 |
| Qwen3-Coder-30B-A3B | 12.89 / 132.5 | 11.89 / 131.9 (4, 2.0%) | 1.084 | 1.004 | 1.00 |
| Ornith-1.5-35B-A3B | 9.92 / 61.27 | 8.57 / 61.0 (4, 1.6%) | 1.158 | 1.005 | 1.00 |
| gemma-4-E4B | 15.22 / 514.7 | 15.06 / 508.3 (1) | 1.011 | 1.013 | 1.49 |

### 16-inch M1 Max, single runs

The v3 runs of gemma-4-26B-A4B span 10.17 to 12.96 over 18 runs, with a median of 11.68, so its single-run ratios say little. Use the blocks above for that model.

| Model | Newer driver decode / prefill 512 | v3 median decode / prefill (runs, decode spread) | Decode ratio | Prefill ratio | Start load |
|---|---|---|---|---|---|
| gemma-4-26B-A4B | 11.96 / 116.51 | 11.68 / 116.4 (18, 23.9%) | 1.024 | 1.001 | 1.03 |
| gemma-4-26B-A4B | 11.85 / 116.72 | 11.68 / 116.4 (18, 23.9%) | 1.014 | 1.003 | 1.06 |
| gemma-4-31B | 9.27 / 63.05 | 10.09 / 63.2 (1) | 0.919 | 0.998 | 1.53 |
| gemma-4-E4B | 31.98 / 367.03 | 30.45 / 366.7 (3, 0.3%) | 1.050 | 1.001 | 1.22 |
| Ornith-1.5-35B-A3B | 8.62 / 35.84 | 8.48 / 36.0 (1) | 1.017 | 0.996 | 1.25 |
| Qwen3-Coder-30B-A3B | 12.09 / 103.82 | 11.65 / 102.4 (2, 0.6%) | 1.037 | 1.014 | 1.25 |
| Qwen3.5-9B | 38.87 / 309.19 | 37.53 / 309.6 (2, 0.1%) | 1.036 | 0.999 | 1.37 |
| Qwen3.6-35B-A3B | 14.05 / 117.91 | 13.75 / 117.5 (1) | 1.022 | 1.003 | 1.08 |

### 13-inch M1, single runs

gemma-4-E4B on the newer driver: 9.02 / 111.21, 9.05 / 111.59 and 9.08 / 110.0 (decode / prefill 512), with start loads of 1.21, 1.10 and 1.50. The interleaved block above gives a decode ratio of 1.014 and a prefill ratio of 0.996. No other 13-inch M1 row is published for the newer driver. Decode on some models on this chip fell later in the day.

## Set the CPU governor for local AI

Decode speed on the 13-inch M1 and the 16-inch M1 Max changed with the CPU governor in our tests with no ANE work running. The Linux default governor, schedutil, held the clocks low during decode. The performance governor kept them at the top.

Every row names its driver, governor and ANE state. "v3" is the private ICD at Mesa git `6543eeb7df7`. "package" is the installed driver at Mesa git `69bde15340`. Rows before 2026-10-11 22:36Z did not record the governor and say "schedutil (default, not recorded)". All rows are gemma-4-E4B on the 13-inch M1 unless the first column says otherwise. All rows use the wheel built from main at `e57cb301`. Prefill moved by 1.1% or less in the interleaved blocks.

| Chip, model | Driver | Governor | ANE filler | Decode (tokens per second) | Kind |
|---|---|---|---|---|---|
| 13-inch M1, gemma-4-E4B | v3 | schedutil | off | 10.65, 10.66, 10.63 | interleaved block, one session |
| 13-inch M1, gemma-4-E4B | v3 | performance | off | 15.27, 15.34, 15.17 | same block, ratio 1.434 |
| 13-inch M1, gemma-4-E4B | package | schedutil (default, not recorded) | off | 9.02, 9.05, 9.08 | single runs |
| 13-inch M1, gemma-4-E4B | package | schedutil (default, not recorded) | on | 9.02, 8.98, 8.97 | arm of an interleaved block against v3 |
| 13-inch M1, gemma-4-E4B | package | performance | on | 9.18 | one run |
| 16-inch M1 Max, gemma-4-26B-A4B | v3 | schedutil | off | 10.40, 10.39 | interleaved block, ratio 1.231 |
| 16-inch M1 Max, gemma-4-26B-A4B | v3 | performance | off | 12.84, 12.79, 12.80 | same block |
| 14-inch M2 Max, gemma-4-26B-A4B | package | schedutil (default, not recorded) | on | 12.22, 12.20, 12.08 | arm of an interleaved block against v3 |
| 14-inch M2 Max, gemma-4-26B-A4B | package | performance | on | 14.21 | one run |
| 14-inch M2 Max, Qwen3.6-35B-A3B | package | schedutil (default, not recorded) | on | 14.55, 14.54, 14.55 | arm of an interleaved block against v3 |
| 14-inch M2 Max, Qwen3.6-35B-A3B | package | performance | on | 14.63 | one run |

The first schedutil run of the 16-inch M1 Max block read 1.77 tokens per second, with the machine busy at its start (64 W, fans at 2864 rpm). It is left out of the table. With it, the median is 10.39 and the ratio is 1.232.

The 13-inch M1 run at 9.18 started with a load average of 1.37, above the 0.5 target, so its number may be low.

The 13-inch M1 and 16-inch M1 Max ratios compare two governors in one session, on one driver, with no ANE work running. The 13-inch M1 rows with the ANE filler on all use the package driver. Under both governors they read about 9 tokens per second. The filler-off performance block used the v3 driver, so the gap between 15.27 and 9.18 mixes a driver difference, an ANE difference and a difference in hour. We have not separated them. A same-driver test with the filler on and off is queued. On the 14-inch M2 Max with the filler on, the performance rows are single runs against the schedutil block arms from earlier in the day. They read 16.5% higher for gemma-4-26B-A4B and 0.5% higher for Qwen3.6-35B-A3B. That is not an interleaved comparison. The 16-inch M1 Max has one performance row with the filler on, gemma-4-26B-A4B only, in the generated table below.

The 14-inch M2 Max filler-off case is not measured.

To try it, read the current governor so you can put it back:

```sh
cat /sys/devices/system/cpu/cpufreq/policy0/scaling_governor
for p in /sys/devices/system/cpu/cpufreq/policy*; do echo performance | sudo tee "$p/scaling_governor"; done
```

To restore, write the value you read back to each policy. The setting does not survive a reboot.

If you run work on the ANE, do not expect the 13-inch M1 gain from the table above. In one 30-second check on the 13-inch M1, with two ANE processes running, the larger-core policy read its maximum clock on all six reads, five seconds apart, under schedutil. Decode with the filler on was about 9 tokens per second under both governors. We have not isolated why.

The serve process raises `uclamp_min` in both arms of this measurement (see [install-omarchy.md](install-omarchy.md)). On the 16-inch M1 Max, serving gemma-4-26B-A4B (4-bit) with that process, decode read 13.62 tokens per second under `schedutil` and 13.93 under `performance`, a ratio of 1.023 over four interleaved rounds, with identical text in all 24 requests. The direct gemma-4-26B-A4B rows for the same chip in the table above gain 23 percent. They are a different measurement. At idle the `performance` governor draws about 2 W more system power (10.33 W against 8.39 W). We keep the kernel's default governor, and the installer does not change it. The record is in [receipts/2026-10-17-governor-serve-idle](../receipts/2026-10-17-governor-serve-idle/README.md).

## Generated scoreboard tables (per chip)

<!-- BEGIN GENERATED: bench-chip:g13c -->
### 16-inch M1 Max (G13C)

| Model | Decode | Prefill | Driver | Wheel | Runs | Governor | Control | Flags |
|---|---|---|---|---|---|---|---|---|
| Qwen3-4B | 107.16 / 104.53 = 102.5% | 894.77 / 660.26 = 135.5% | Honeykrisp (lab package) 53ad9af196f5 | 3603d8b07 | n=25 | performance (filler off) | - |  |
| Qwen3.5-9B | 63.47 / 57.77 = 109.9% | 470.32 / 388.31 = 121.1% | Honeykrisp (lab package) 53ad9af196f5 | 3603d8b07 | n=25 | performance (filler off) | - |  |

_A cell shows Linux tokens per second, or Linux / macOS = share where both sides produce identical tokens. Governor: the CPU governor, with the ANE filler off or on._
<!-- END GENERATED: bench-chip:g13c -->

The 16-inch M1 Max rows above are the 2026-11-27 parity cells on Mesa pin `53ad9af196f5`: 5 interleaved pairs, decode and prefill greedy SHAs matching macOS on every run.

<!-- BEGIN GENERATED: bench-chip:g13g -->
### 13-inch M1 (G13G)

| Model | Decode | Prefill | Driver | Wheel | Runs | Governor | Control | Flags |
|---|---|---|---|---|---|---|---|---|
| Qwen3-4B | 24.374 / 23.172 = 105.2% | 231.646 / 170.024 = 136.2% | Honeykrisp (lab package) 53ad9af196f5 | d56f6af03f | n=25 | performance (filler on) | - |  |
| Qwen3.8-2B | 52.310 / 49.062 = 106.6% | 517.584 / 347.333 = 149.0% | Honeykrisp (lab package) 53ad9af196f5 | d56f6af03f | n=25 | performance (filler on) | - |  |

_A cell shows Linux tokens per second, or Linux / macOS = share where both sides produce identical tokens. Governor: the CPU governor, with the ANE filler off or on._
<!-- END GENERATED: bench-chip:g13g -->

<!-- BEGIN GENERATED: bench-chip:g14c -->
### 14-inch M2 Max (G14C)

_preemption kernel option on_

| Model | Decode | Prefill | Driver | Wheel | Runs | Governor | Control | Flags |
|---|---|---|---|---|---|---|---|---|
| Qwen3.8-2B | 215.41 / 212.82 = 101.2% | 2282.75 / 1766.07 = 129.3% | Honeykrisp (lab package) 53ad9af196f5 | 3603d8b07 | n=25 | performance (filler on) | - |  |

_A cell shows Linux tokens per second, or Linux / macOS = share where both sides produce identical tokens. Governor: the CPU governor, with the ANE filler off or on._
<!-- END GENERATED: bench-chip:g14c -->

## Concurrent agent slots across eGPUs

[`bench_egpu_pool.py`](../scripts/bench_egpu_pool.py) measures **one agent
slot per card** on one Linux host. The [device pool](serve.md#egpu-device-pool)
runs one model replica per pinned process. It uses the first external card,
then the first two, then all three, in backend order. This measures concurrent
requests, not model sharding or batching multiple streams on a single GPU.

Use a reserved, idle host outside the serving rotation. It needs Python 3.11+,
a release `mlx-omarchy` wheel with device pinning and `pci_bus` in
`mx.device_info()`, MLX-LM, and a local quantized snapshot that fits on
each card. Set `VK_DRIVER_FILES` to the colon-separated Vulkan ICD manifests.
Check that three distinct PCI devices report `external: true`,
`device_type: discrete` and `vulkan_available: true` in the JSON inventory.
For a driver without a readable VBIOS version, export `EGPU_FIRMWARE_N`
with the firmware version for backend index `N`.

```bash
export MLX_OMARCHY_ALLOW_NON_APPLE=1
export EGPU_POOL_MODEL=/path/to/local/Qwen3-4B-Instruct-2507-4bit
export EGPU_POOL_RECEIPT="$PWD/egpu-pool.json"  # new file
mlx-omarchy-info --list-devices --json
flock -n /tmp/m1-gpu.lock timeout -k 15s 30m \
  python3 scripts/bench_egpu_pool.py --model "$EGPU_POOL_MODEL" --output "$EGPU_POOL_RECEIPT"
python3 scripts/ci/egpu_pool_receipt.py "$EGPU_POOL_RECEIPT"
```

Each width gets one untimed warmup and three timed rounds. Each generation
records the worker's Vulkan compute dispatch count.
Every slot generates 64 greedy tokens from the same prompt with EOS disabled.
The workers must match the solo token-ID digest and their decode windows must
overlap. A lost worker, short output, missing temperature or failed Vulkan
reopen stops the run.

- **Wall tok/s** is the median round rate. A round divides actual completion
  tokens across all slots by one wall interval, from the first submission
  through the last reply, including prefill and IPC. **Scaling factor** is
  that median divided by the one-card median. On mixed cards the first
  card sets the baseline; the slowest reply sets the end of each round.
- **Per-card decode tok/s** uses the 63 gaps between the first and last
  tokens. These rates exclude prefill and are not added to get wall tok/s.
- **Temperature (°C)** is sampled outside the timer before and after each
  round, using the hottest `hwmon` channel on the card's PCI device or
  `nvidia-smi` GPU temperature by PCI bus. The table reports first, last
  and highest sampled readings, not a continuous peak.

For CI, dispatch [eGPU pool scaling](../.github/workflows/egpu-pool.yml)
on `main` with a dedicated `self-hosted, linux, omarchy-egpu-pool` runner.
Configure its `python3`, `VK_DRIVER_FILES`, `EGPU_POOL_MODEL` and any
firmware overrides as above. The job recomputes the table from the raw
rounds, writes it to the run summary and uploads `egpu-pool.json` as
`egpu-pool-<run_id>-<attempt>`. Pull requests run the contract tests only.

## Agent slots on one eGPU with a shared prefix

[`bench_egpu_slots.py`](../scripts/bench_egpu_slots.py) measures **4, 8 and 16
agent slots on one card**. One pinned MLX-LM server process owns the card:
[`egpu_slots_server.py`](../scripts/egpu_slots_server.py) runs the pinned
0.31.3 server with `--prompt-cache-size 1`, decode and prompt concurrency 16,
a listen backlog that admits a whole wave, and two read-only probe routes.
Every slot sends the same system prompt (the agent rules and tool schema in
[`ci/egpu_slots_receipt.py`](../scripts/ci/egpu_slots_receipt.py)) plus a
private task tail. The server serves the shared prefix from its prompt cache
and decodes the private tails in one batch.

Unset `__EGL_VENDOR_LIBRARY_FILENAMES` first: jw16's `/etc/environment` pins it to the
Mesa EGL vendor, and under that pin the NVIDIA ICD loads but refuses `vkCreateInstance`
(the loader reports `VK_ERROR_INCOMPATIBLE_DRIVER` as if no driver were installed). Both
benchmarks refuse to start while it is set.

The host requirements are those of the per-card benchmark above: Python 3.11+,
a release `mlx-omarchy` wheel with device pinning and `mlx-omarchy-info`,
MLX-LM, and a local quantized snapshot that fits on the card. The first
external Vulkan card in backend order is used.

```bash
export MLX_OMARCHY_ALLOW_NON_APPLE=1 MLX_OMARCHY_FOREIGN_ICD=1
export VK_DRIVER_FILES=/path/to/nvidia_icd.json   # the card's ICD manifest only
export EGPU_POOL_MODEL=/path/to/local/Qwen3-4B-Instruct-2507-4bit
export EGPU_SLOTS_RECEIPT="$PWD/egpu-slots.json"  # new file
mlx-omarchy-info --list-devices --json
flock -n /tmp/m1-gpu.lock timeout -k 15s 40m \
  python3 scripts/bench_egpu_slots.py --model "$EGPU_POOL_MODEL" --output "$EGPU_SLOTS_RECEIPT"
python3 scripts/ci/egpu_slots_receipt.py "$EGPU_SLOTS_RECEIPT"
```

A **cold wave** of four slots runs first against the empty cache and must
report zero cached tokens in every slot. Each level then gets one warm-up
wave and three timed rounds. Every wave reads the server's Vulkan dispatch
counters over the probe route before and after; a wave without compute
dispatches fails. Every slot generates 128 greedy tokens. A short completion,
a slot that evaluates more prompt tokens than its private tail allows, or a
greedy output that differs from the warm-up fails the run. The card
temperature is sampled every 0.5 s for the whole run, with a sample
bracketing every level.

- **Aggregate tok/s** is the median round rate: all completion tokens across
  the slots divided by one wall interval from the first submission to the
  last reply, including prefill and HTTP.
- **Median and worst slot tok/s**: per slot, the 127 gaps between its first
  and last token, median over the three rounds; the worst slot is the minimum
  across slots. **Slot share** divides the median slot by its 4-slot value.
- **Shared prefix** is `usage.prompt_tokens_details.cached_tokens`, median per
  level. The private part is bounded by the tail's byte length plus 16
  chat-template tokens.
- **TTFT** is the median time to a slot's first token, including the queue
  and the tail prefill.
- **Peak °C** is the hottest sample inside the level window; the summary
  line gives the run maximum. Fewer than one sample per second of a level,
  or a gap over three seconds inside one, fails validation.

For CI, dispatch [eGPU shared-prefix slots](../.github/workflows/egpu-slots.yml)
on `main` with the `self-hosted, linux, omarchy-egpu-pool` runner. Configure
`EGPU_POOL_MODEL` and `VK_DRIVER_FILES` on the runner; the workflow sets the
two `MLX_OMARCHY_*` switches. The step summary carries the table, and
`egpu-slots.json` with the server log upload as
`egpu-slots-<run_id>-<attempt>`. Pull requests run the contract tests and the
planted-defect suite only.
## Ten-minute thermal soak of the eGPU pool

[`bench_egpu_pool_soak.py`](../scripts/bench_egpu_pool_soak.py) holds **eight
agent slots on every external Vulkan card for ten minutes** and fails if any
card reaches **90 °C**. Each card gets its own pinned server and an even share
of the eight slots: one card carries all eight, two carry four each. The host
requirements and the prompts are those of the shared-prefix benchmark above.

```bash
export MLX_OMARCHY_ALLOW_NON_APPLE=1 MLX_OMARCHY_FOREIGN_ICD=1
export VK_DRIVER_FILES=/path/to/a_icd.json:/path/to/b_icd.json   # one manifest per card driver
export EGPU_POOL_MODEL=/path/to/local/Qwen3-4B-Instruct-2507-4bit
export EGPU_SOAK_RECEIPT="$PWD/egpu-pool-soak.json"  # new file
flock -n /tmp/m1-gpu.lock timeout -k 15s 20m \
  python3 scripts/bench_egpu_pool_soak.py --model "$EGPU_POOL_MODEL" --output "$EGPU_SOAK_RECEIPT"
python3 scripts/ci/egpu_pool_soak_receipt.py "$EGPU_SOAK_RECEIPT"
```

Every card is sampled every 0.5 s, from the first request on, at its hottest
sensor. The first sample at or over the ceiling stops all servers; the receipt
is still written and both commands exit 1. `--ceiling-c` sets a lower ceiling;
a higher one is refused. The receipt lists each card's peak temperature, its
margin to the ceiling and when the peak occurred, and names any external card
without a usable Vulkan driver, which the soak does not measure.

A run below the ceiling passes only if every card was under load for the full
600 s: gaps between waves of at most 2 s, at least 95% of the time inside a
wave, all slots decoding together, and no temperature gap over 3 s.

For CI, dispatch [eGPU pool thermal soak](../.github/workflows/egpu-pool-soak.yml)
on `main` with the runner configured as above. The table goes to the run
summary, and `egpu-pool-soak.json` with the server logs uploads as
`egpu-pool-soak-<run_id>-<attempt>`, also when the soak fails.


## Agent slots on a two-eGPU pool (llama.cpp)

[`bench_egpu_pair_llama.py`](../scripts/bench_egpu_pair_llama.py) measures **4, 8 and 16
agent slots on two external GPUs together**, against each card alone, when the two cards
run different llama.cpp backends: the Arc Pro B60 through the Vulkan build with the Intel
ICD pinned and `--device Vulkan0`, the RTX 5060 Ti through the CUDA build with every
Vulkan variable unset.

- **Split:** pooled slots divide in proportion to the rates the two cards reached alone at
  the same slot count. Each card gets at least one slot.
- **Aggregate tok/s:** all completion tokens over the wall time of the wave, so the slower
  card's finish counts.
- **Scaling:** pooled aggregate over the *faster* single card at the same slot count. A
  pool that does not scale is a valid receipt and the table says so.
- **Temperature:** both cards are sampled at 2 Hz — NVIDIA through `nvidia-smi`, the B60
  through its xe hwmon. Every arm starts with both cards at or below 50 °C, and peaks are
  reported per card and arm.

It needs both cards free, a GGUF that fits each card, and the two llama.cpp builds. The run
refuses to start when another process holds the NVIDIA card or a port is already serving.

```sh
python3 scripts/bench_egpu_pair_llama.py \
  --model /path/to/model.gguf --prompt-file prompt.txt --output egpu-pair-llama.json \
  --vulkan-binary ~/src/llama.cpp/build-vk-r13/bin/llama-server \
  --cuda-binary ~/src/llama.cpp/build-cuda-5060/bin/llama-server \
  --source-commit "$(git rev-parse HEAD)"
python3 scripts/ci/egpu_pair_llama_receipt.py egpu-pair-llama.json
```

## Agent slots on two pooled eGPUs

[`bench_egpu_pair.py`](../scripts/bench_egpu_pair.py) measures **4, 8 and 16
agent slots on two external GPUs together**, against each card alone. Every card
has its own pinned MLX-LM server and the workload is the shared-prefix one above.
One run holds three arms: card 0 alone, card 1 alone, both.

- **Split:** pooled slots divide in proportion to the rates the two cards reached
  alone at the same slot count. Each card gets at least one slot.
- **Aggregate tok/s:** all completion tokens over the wall time of the wave, so
  the slower card's finish counts.
- **Scaling:** pooled aggregate over the *faster* single card at the same slot count.
- **Temperature:** each card is sampled every 0.5 s. Every arm starts with both
  cards at or below 50 °C, and peaks are reported per card and slot count.

It needs two external Vulkan GPUs that no other process is using, the
`mlx-omarchy` wheel, `mlx-lm` 0.31.3 and a local quantized snapshot. Reserve the
GPUs through the host's GPU queue, then run:

```sh
export MLX_OMARCHY_ALLOW_NON_APPLE=1 MLX_OMARCHY_FOREIGN_ICD=1
export VK_DRIVER_FILES=/usr/share/vulkan/icd.d/nvidia_icd.json:/usr/share/vulkan/icd.d/intel_icd.json
export EGPU_POOL_MODEL=/path/to/local/Qwen3-4B-Instruct-2507-4bit
export EGPU_PAIR_RECEIPT="$PWD/egpu-pair.json"  # new file
python3 scripts/bench_egpu_pair.py --model "$EGPU_POOL_MODEL" --output "$EGPU_PAIR_RECEIPT"
python3 scripts/ci/egpu_pair_receipt.py "$EGPU_PAIR_RECEIPT"
```

A card without a readable VBIOS version also needs `EGPU_FIRMWARE_<index>`.

To publish, store the receipt on the runner's host as
`~/.cache/omarchy-mlx/egpu-pair/<sha256>.json` and dispatch
[eGPU pair slots](../.github/workflows/egpu-pair.yml) from `main` with that
SHA-256. The job checks the hash and the source commit, recomputes every number
from the raw waves, writes the table to the step summary and uploads
`egpu-pair-<run_id>-<attempt>`.

## Batch decode on the NVIDIA eGPU (RTX 5060 Ti 16 GB, jw16)

Continuous-batching concurrency on the fleet's NVIDIA node (llama.cpp CUDA,
build 258, `a4e5552db`): Qwen3.5-9B-Q4_K_M, 64 greedy tokens per stream,
temp 0, N slots on one server, one client per stream.

| Batch | Streams | Wall | Tokens | Aggregate tok/s | Mean per-stream decode |
|---|---|---|---|---|---|
| N=1 | 1 | 1.2 s | 64 | 53.14 | 63.73 |
| N=8 | 8 | 3.60 s | 512 | 142.41 | 27.95 |

- Aggregate = total completion tokens / end-to-end client wall (512 tokens
  in 3.596 s = 142.41).
- Per-stream decode = each slot's own server decode rate (64 tokens /
  ~2.35 s = 26.8-31.3 tok/s; mean 27.95). It excludes the prompt eval and
  the connection ramp, which the aggregate includes: the eight 24-token
  prompts absorb ~1.2 s inside the continuous batch before the decode
  phase, which is why 27.95 x 8 (223.6 tok/s decode-only server rate) and
  142.41 (end-to-end) are both correct and differ.
- Scaling: aggregate 2.68x from N=1 to N=8; per-stream decode settles at
  ~44% of solo while the card serves the batch.
- Receipt in this tree:
  `receipts/2026-12-04-r97-jw16-concurrency/` (runner RESULT lines with the
  full-precision wall, both server logs, README).
