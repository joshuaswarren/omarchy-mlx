# 13-inch M1: Vulkan card cell against the macOS Metal cells (2026-12-27)

The Vulkan-vs-Metal parity-card harness run on the 13-inch M1 (8-core GPU,
G13G). The Vulkan leg ran on 2026-12-27 under Linux with the v0.7.57 release
wheel. The Metal column is the macOS cell of the same machine and the same
cell definition from 2026-11-27 (`docs/bench-rows.tsv`, 25 runs). The Metal
leg was not run again in this session: the machine was in Linux, and a macOS
comparison window is a reboot that this lane does not perform.
`metal-leg.sh` in this directory is the payload for that window; it has
passed `bash -n` and has not been executed on a Mac.

## Cells

Card cell: prompt "The history of France begins in antiquity." tiled to 512
tokens, 128 greedy decode tokens with tokens 2..N timed, a single-forward
prefill, one discarded warm-up then 5 timed runs, SHA-256 of the greedy ids
per run. Runner `scripts/wheel_card_row.py --installed` at
`6728bee2ffbe626c511e2f370c094f65564c9212`.

| Model | Side | Decode tok/s | Prefill 512 tok/s | Runs | Decode digest |
|---|---|---|---|---|---|
| Qwen3.8-2B-mlx-4Bit (`0867d98b`) | Vulkan, this run | **47.65** (47.03 to 48.19) | **565.35** (563.30 to 566.14) | 1 + 5 | `697272134f42` |
| Qwen3.8-2B-mlx-4Bit (`0867d98b`) | Metal, 2026-11-27 | 49.062 | 347.333 | 25 | n/a in this tree |
| Qwen3-4B-Instruct-2507-4bit (`50d42775`) | Vulkan, this run | **22.06** (21.52 to 22.24) | **237.12** (236.27 to 237.59) | 1 + 5, third attempt | `efb521ae04af` |
| Qwen3-4B-Instruct-2507-4bit (`50d42775`) | Metal, 2026-11-27 | 23.172 | 170.024 | 25 | n/a in this tree |

Vulkan against the macOS cell for the 2B: decode 47.65 / 49.062 = **97.1%**,
prefill 565.35 / 347.333 = **162.8%**. Spread over the 5 timed runs: decode
2.5%, prefill 0.5%. All 5 greedy outputs are identical within each mode
(decode `697272134f42278839661db04c2fc01ff34a63a61a50ed58d4fcbc7a111d48e0`,
prefill `3fdba35f04dc8c462986c992bcf875546257113072a909c162f7e470e581e278`).
The decode digest is the one the 40 G13G legs of the 2026-11-28 resnorm
receipt produced for this cell (`receipts/2026-11-28-g13g-resnorm.md`).

Vulkan against the macOS cell for the 4B: decode 22.06 / 23.172 = **95.2%**,
prefill 237.12 / 170.024 = **139.5%**. Spread over the 5 timed runs: decode
3.3%, prefill 0.6%. All 5 greedy outputs are identical within each mode. The
decode digest is `efb521ae04afaad6f2309bc14d21462c72f0a5c836832c1a18d4ddb439e7c7f9`,
the one the 2026-11-28 resnorm receipt records for the 4B cell. The prefill
cell hashes a single argmax token, id 13 for both models, so both prefill
digests read `3fdba35f...`.

For the same machine and cell, the 2026-11-27 Linux rows measured 52.310
decode and 517.584 prefill tok/s for the 2B and 24.374 and 231.646 for the 4B
(25 runs, wheel `d56f6af03f`, lab Mesa package `53ad9af196f5`). Today's decode
is 9% below those rows for the 2B and 9.5% for the 4B; prefill is 9% above
for the 2B and 2.4% for the 4B. The driver differs (today the system Mesa
`bd50f40123`) and the host was above its quiet target; the cause is not
isolated.

Card row as `wheel_card_row.py` prints it with the macOS columns filled:

| Machine | Model | ctx | Vulkan | Vulkan prefill | macOS | macOS prefill | share | runs | digest | Mesa |
|---|---|---|---|---|---|---|---|---|---|---|
| 13-inch M1 MacBook Pro (8-core GPU) | `SiddhJagani/Qwen3.8-2B-mlx-4Bit` (`0867d98b`) | 512 | 47.65 tok/s | 565.35 tok/s | 49.06 tok/s | 347.33 tok/s | 97.1% | 5 timed / 5+1 runs | `697272134f42` | `bd50f40123` |
| 13-inch M1 MacBook Pro (8-core GPU) | `mlx-community/Qwen3-4B-Instruct-2507-4bit` (`50d42775`) | 512 | 22.06 tok/s | 237.12 tok/s | 23.17 tok/s | 170.02 tok/s | 95.2% | 5 timed / 5+1 runs | `efb521ae04af` | `bd50f40123` |

## The 4B cell: two refusals, then a pass

The first two Vulkan attempts (13:11Z and 13:18Z) stopped in the first decode
step, at the 512-token prompt prefill:

```
RuntimeError: [omarchy] vkAllocateMemory failed: VK_ERROR_OUT_OF_DEVICE_MEMORY
(request=1572864 bytes; active=3574169600 quarantined=0 bytes; cache released)
```

The second failed with the same error at `active=3767083008`. The allocator
had already fallen back to the host-visible heap, waited for completions and
released its buffer caches (`overlay/mlx/backend/omarchy/allocator.cpp`). At
both attempts 4.6 to 4.9 GB of system memory was available while two
llama-server processes (RSS 1.0 GB and 2.7 to 3.6 GB, both on CPU, neither
holding the render node) and the desktop were resident.

The third attempt (15:05:03Z) completed: decode 22.06 tok/s, prefill 237.12
tok/s, five identical greedy outputs per mode. Same wheel (the same
`libmlx.so` bytes), venv recipe, harness commit, model file, boot and cell;
the one change on the host is that the larger llama-server (darkhorse's CPU
engine) had exited. Available memory was
6.4 GB at the start and 7.5 GB after, against 4.6 to 4.9 GB during the
refusals. The refusal is host memory pressure from the resident engines on a
16 GB machine, not the cell: the 4B card cell needs about 6 GB free.

## Conditions of the Vulkan leg

| | |
|---|---|
| Host | 13-inch M1 (G13G B1), 8 GPU cores, 15 GB, Linux 7.3.0-6-1-ARCH, up 10 days |
| Driver | Mesa 27.0.0-devel Borealis, git `bd50f40123` (system package `mesa-aurora 26.3.0_devel.20261201`), system aurora ICD, Vulkan 1.4.370; not the qualified pin `53ad9af196f5` the 2026-11-27 Linux rows used |
| Firmware | not captured: the Vulkan device reports no firmware identity |
| Model files | 2B `model.safetensors` sha256 `b0d5de688567bf4acd5e421027acd410dabcdc255a5bd46fdbf06c75dc2e6863` (1,059,404,429 bytes), 4B `model.safetensors` sha256 `2a73c6c248601ab904e035548abd8e6abb65ea27dcb5f342fb0a8910eb44173f` (2,263,022,417 bytes): the Hub's LFS oids at the pinned revisions, confirmed against the Hub API on 2026-12-27. A local Hub cache may store the same bytes under another name, so read the hash from the Hub, not from a cache file name |
| Wheel | `mlx_omarchy-0.32.4.dev202612181529+850e994a-cp314-cp314-linux_aarch64.whl`, release v0.7.57, sha256 checked against the release `SHA256SUMS` |
| Loaded binaries | `libmlx.so` `8688cbbe73ac0935...`, `core.cpython-314-aarch64-linux-gnu.so` `bb56eabc4725e0fe...`; `mlx_provenance.py` `verified=match` |
| mlx-lm | 0.31.3 with the installer's vendored serve patches (`scripts/apply-mlx-lm-patches.sh`, series `patches`), transformers 5.16.1 |
| Environment | `MLX_OMARCHY_DEFER_TOKENS=0`, no other `MLX_OMARCHY*` or `VK_*` variable |
| Governor | schedutil, power profile balanced |
| Load | 1-minute load average 2.65 at the start and 3.56 at the end for the 2B leg (2.35 and 2.91 for the first 4B retry, 3.19 and 2.36 for the 4B run that completed), above the 0.5 quiet target, so the numbers may be low |
| GPU sharing | render-node holders at start and end are the desktop session only (Hyprland, quickshell, Xwayland); no other GPU process appeared |
| Temperatures | 32 to 49 C |
| Lock | `/tmp/m1-gpu.lock` held for the whole leg, inside a live ssh session |
| Dispatch trace | not captured: `wheel_card_row.py` records throughput and output ids only |

The macOS cells were measured with the stock upstream stack
(`m3_macos_baseline.py`, decode 128, ctx 512). They are 30 days older than the
Vulkan leg and were not re-measured, so the two columns are not a same-day
pair.

Raw Linux output. `linux/leg1/` holds the measured leg (`leg-env.txt`,
`provenance.txt`, `card-2b-ctx512.log`) and the first 4B attempt
(`card-4b-ctx512.log`); `linux/leg2-4b-retry/` holds the second 4B attempt;
`linux/leg3-4b/` holds the 4B run that completed (`cardrow-4b-ctx512.json`,
`leg-env.txt`, `provenance.txt`, `card-4b-ctx512.log`).
`linux/leg1/attempt-1303Z-detached-killed.log` is the console of an earlier,
detached attempt at 13:03Z that the host's orphan-lock sweep ended after the
model fetch; it carries no numbers, and its high 1-minute load is this lane's
own wheel install seconds earlier. `linux/host-state.txt` holds the memory,
engine and render-node readings behind the conditions table.

## Reproduce

Vulkan leg, on an Apple Silicon Linux host with the release wheel and a
network connection, from a checkout at the commit above:

```
python3 -m venv ~/card-venv
~/card-venv/bin/python -m pip install mlx_omarchy-0.32.4.dev202612181529+850e994a-cp314-cp314-linux_aarch64.whl \
    'mlx-lm==0.31.3' 'transformers==5.16.1' huggingface_hub
bash scripts/apply-mlx-lm-patches.sh ~/card-venv
REPO=$PWD OUT=/path/to/out VENV_PY=~/card-venv/bin/python bash vulkan-leg.sh
```

`vulkan-leg.sh` takes the GPU lock, records the environment, prints the
provenance line (it stops unless `verified=match`), then runs the 2B and 4B
cells. Run it inside the ssh session; a detached copy has no live session
and the host's orphan-lock sweep ends it.

Metal leg, while the same machine sits in a macOS comparison window:

```
ssh <mac> 'bash -s' < metal-leg.sh
ssh <mac> 'touch ~/w7k-window-done'
```

`metal-leg.sh` fetches `scripts/m3_macos_baseline.py` at the same commit by
sha256, builds a venv with stock `mlx==0.32.4` and `mlx-lm==0.31.3`, runs the
same two cells and prints a base64 archive of the cell files
(`decode-<model>-512.json`, `prefill-<model>-512.json`).

Pair the sides in three commands. The Vulkan leg writes one card-row file, so
first split it into the twin's per-cell files with `cardrow_to_cells.py`
(fields are copied, nothing is recomputed):

```
python3 cardrow_to_cells.py cells linux/leg1/cardrow-2b-ctx512.json
python3 scripts/m3_compare_card.py --chip "13-inch M1 (G13G)" \
    --linux cells/decode-2b-512.json cells/prefill-2b-512.json \
    --macos <macos out>/decode-2b-512.json <macos out>/prefill-2b-512.json
```

`m3_compare_card.py` refuses the whole pair unless model revision, prompt,
decode budget, warm-ups and greedy ids agree, then prints `bench-rows.tsv`
lines. Checked on this receipt: the split cells load, a macOS cell with 64
decode tokens is refused (`decode_tokens differs (128 vs 64)`) and one with
other greedy ids is refused (`output SHA parity broken`). No Metal cell has
gone through it yet.
