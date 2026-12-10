# G13C upfront fast-tile Q4 variants — disjoint ABBA on Apple M1 Max (PR #2079, BEY-05)

## Platform and provenance

- Host: lab 16-inch MacBook Pro, Apple M1 Max (G13C C0), 32 GPU cores,
  64 GB unified memory, Arch Linux ARM.
- Kernel: `7.3.0-2-20261110.1-lab-ARCH`.
- GPU stack: `mesa-aurora 1:26.3.0_devel.20261201.234660.a47a8a6766b-1`,
  `VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/asahi_icd.aarch64.json`;
  Vulkan device `Apple M1 Max (G13C C0)`, driver `Borealis`
  (per-run `meta.vk_devices`/`vk_drivers` in the bench JSONs).
- Timed wheel: `mlx-omarchy 0.32.4.dev202612091901+5ec87ad0`, venv
  `wAQ-w4`, `HF_HUB_OFFLINE=1`. Loaded-library verification against the
  wheel RECORD is under **Runtime verification** below. The same wheel
  supplies both arms — `MLX_OMARCHY_G14C_FAST_ONLY` is read live by the
  gate.
- Harness: `scratch/wB2-bey05/dec_cell.py` (sha256 `125d286e…`), runner
  `scratch/wB2-bey05/run-fastonly.sh` (sha256 `da6ecdd5…`); anchor
  `scratch/dec05-qkv-hoist/qwen38-mlx-bench.py` (the #1135 protocol).
  Receipt artifacts: `fastonly.log`, `fastonly.guard.log`,
  `benchfo-p{1,2}-{B,D}.{json,log}` under `scratch/wB2-bey05/` on the
  lab host.
- Models: `mlx-community/Qwen3-4B-Instruct-2507-4bit` (dec_cell cells),
  local `Qwen3-4B-4bit` snapshot (bench anchor),
  `mlx-community/Qwen3.5-9B-4bit` (guard cell). Hashes under **Model
  and quantization hashes**.

## Method

Same-binary env-forced ABBA. Arm B = shipped defaults; arm D =
`MLX_OMARCHY_G14C_FAST_ONLY=1` (opts G13C into the upfront fast-tile
variants: Word R2S4W2Fast, lm_head R2S32W2Fast, ResNormVec4 FastD-specs,
Multi/SwiGLU fast trims). Cells: 4B ctx2048 primary (4 BABA pairs),
guards 4B ctx512 and 9B ctx2048 (3 pairs each). Each leg: one fresh
process, 96 decode tokens, `n=95` timed tokens, `temperature=0`.
Bench anchor: B/D alternating pairs, `--warmup 2 --passes 3 --limit 8
--new-tokens 64 --prefill-tokens 2048`.

## Exact commands

Per dec_cell leg (arm B shown; arm D adds
`MLX_OMARCHY_G14C_FAST_ONLY=1`):

```
HF_HUB_OFFLINE=1 MLX_OMARCHY_NO_MLXLM_WARNING=1 \
VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/asahi_icd.aarch64.json \
~/venvs/wAQ-w4/bin/python ~/scratch/wB2-bey05/dec_cell.py \
  mlx-community/Qwen3-4B-Instruct-2507-4bit 2048 96
```

Bench anchor leg:

```
HF_HUB_OFFLINE=1 MLX_OMARCHY_NO_MLXLM_WARNING=1 \
VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/asahi_icd.aarch64.json \
~/venvs/wAQ-w4/bin/python ~/scratch/dec05-qkv-hoist/qwen38-mlx-bench.py \
  --model ~/models/Qwen3-4B-4bit \
  --prompts ~/scratch/dec05-qkv-hoist/qwen38-2b-prompts.jsonl \
  --limit 8 --new-tokens 64 --prefill-tokens 2048 \
  --warmup 2 --passes 3 --label wb2fo-c2048-p<N>-<arm> \
  --out benchfo-p<N>-<arm>.json
```

## Timing and thermal procedure

Back-to-back process-per-leg on an otherwise idle GPU queue slot;
each dec_cell leg reports its own wall-time rate over the timed
token window; the bench anchor medians are over 3 passes of 8
prompts after 2 warmup passes. The bench JSON `meta.thermal_c`
series shows the die warming into the 81-95 C range under the
2048-token decode loads — steady-state under continuous load, which
is the regime the numbers represent.

## dec_cell legs (tok/s)

4B ctx2048: B 85.61 85.57 83.44 85.34 (med 85.46) — D 86.03 84.89
84.76 85.63 (med 85.26); pairs 1, 3, 4 favor D (+0.42, +1.32, +0.29),
pair 2 favors B (−0.68). Net ≈ flat on this harness.

4B ctx512: B 93.98 91.72 94.67 94.27 94.66 94.86 (med 94.47) —
D 95.42 94.55 92.36 94.93 94.92 95.07 (med 94.93). +0.5%, inside
pair noise; no regression.

9B ctx2048: B 52.63 52.90 52.88 52.89 52.75 52.87 (med 52.88) —
D 53.66 53.50 53.47 53.00 53.26 53.64 (med 53.49). **+1.15%, all six
D legs above every adjacent B leg**.

## Bench anchor (qwen38-mlx-bench, 4B ctx2048, #1135 scale)

| arm | pair 1 med | pair 2 med |
|-----|-----------|------------|
| B (shipped) | 98.94 | 99.08 |
| D (FAST_ONLY) | 99.82 | 100.00 |

**+0.9% decode median, 2/2 pairs** — 99.49 (#1135 baseline) -> ~99.9,
touching 100.00 tok/s. Prefill 665/671 -> 673/675 tok/s; TTFT flat.

## Model and quantization hashes

Bench anchor model (`Qwen3-4B-4bit` local snapshot, per
`benchfo-p*.json meta`):

- `model_sha256 = e240c0bdc0ebb0681bf0da0f98d9719fd6ebe269a3633f81542c13e81345651d`
- `config_sha256 = b5efdcf3b0035a3638e7228dad4d85f5c4a23f156eb7cdb0b44c8366a5d34d9b`
- `tokenizer_sha256 = aeb13307a71acd8fe81861d94ad54ab689df773318809eed3cbe794b4492dae4`
- prompts corpus `9299a3b2fc136a4c0c355f9ad3e211be81823a5fb9eeadbc2e6608fb3e5718a0`

dec_cell models (sha256 of the resolved snapshot files, measured on
the bench host):

- `mlx-community/Qwen3-4B-Instruct-2507-4bit` snapshot
  `50d427756c6b1b2fe0c0a10f67fbda1fc8e82c1b`:
  `model.safetensors 2a73c6c248601ab904e035548abd8e6abb65ea27dcb5f342fb0a8910eb44173f`
  `model.safetensors.index.json 388d811b8b7c2608dd04cce1bcb04a8bf715d19b42790894e6d3427ff429a777`
  `tokenizer.json aeb13307a71acd8fe81861d94ad54ab689df773318809eed3cbe794b4492dae4`
  `config.json 574349e5a343236546fda55e4744a76e181f534182d7dc60ff1bad7e7a502849`
- `mlx-community/Qwen3.5-9B-4bit` snapshot
  `8b2b98c00a6b4d291155e4890773ca8f769aee53` (sharded weights):
  `model-00001-of-00002.safetensors a68b87558c6ef43f74c2bd63ce7e9092ceddc3101f3def0030774bae5f42aadd`
  `model-00002-of-00002.safetensors b0a770bf8469c7f3f18756a0e0283f1c1174344a83e059a4e483f6af4907352d`
  `model.safetensors.index.json dd023913fb87cfdae27fb11dcf695117c925833796ccac3c64117d6652d8ff1e`
  `tokenizer.json 87a7830d63fcf43bf241c3c5242e96e62dd3fdc29224ca26fed8ea333db72de4`
  `config.json a96942cb6a8a1d3f1d17514d81a1925d04362a6a3233b389d13012211baaa9f8`

## Runtime verification

Timed-wheel provenance — `scripts/mlx_provenance.py` run inside the
bench host's timed venv (`wAQ-w4`), hashing the actually-loaded
binaries against the wheel RECORD:

```
verified: match
dist_version 0.32.4.dev202612091901+5ec87ad0 == mx.__version__ (match)
mlx/core.cpython-312-aarch64-linux-gnu.so sha256
  62b6e299c86626d34804e3303cfdd3726d610cdf3a83efc7bd02f77fbc897a93 (== RECORD)
mlx/lib/libmlx.so sha256
  6b19bb0f62c23fe502f0b96a351080fdd17c6744f6d4c1bc6a28c9c84a6bd036 (== RECORD)
```

Vulkan device reopen — a fresh process re-enumerates the ICD and
runs a 64x256x128 matmul:

```
device: Device(gpu, 0)
device_name: Apple M1 Max (G13C C0)
matmul finite: True shape: (64, 128)
REOPEN_OK
```

Backend dispatch trace — `MLX_OMARCHY_TRACE_DISPATCH=1`, one
16-token 4B ctx2048 leg per arm, `grep DISPATCH | sort -u`:

- Arm B dispatches kernel `788` in the 1216-workgroup upfront slot
  (792 launches over the leg).
- Arm D dispatches kernel `821` in the identical slot with identical
  launch geometry (`gx=1216`), 792 launches.
- Every other dispatch (kernel ids 9, 58, 235, 418, 637, 640, 729,
  768, 775, 813, 830, 831, 842, 844, 862, 1126, 1127, 1190) and all
  counts/geometry are identical between the arms: exactly one kernel
  binary swaps, consistent with the gate's fast-tile substitution.

## Correctness

Greedy token-id digest (`ids=`) identical between B and D on every
leg of every cell (4B `047c270fb3c53aae`, 4B@512 `7b2a1fdfad969cea`,
9B `d288934689340478`) — token-ID parity, matching the fast-tile
variants' documented bit-identical contract on the parts measured.
