# G13C: which causal prefill attention kernel is fastest on the M1 Max

2026-12-23. Apple M1 Max, 32 GPU cores (G13C C0), kernel 7.3.0-6-2-egpu-ARCH,
mesa-aurora 26.3.0-devel (`libvulkan_asahi.so` sha256 `d85408e6...`), diagnostics
build `0.33.0.dev202612210818+diag.ffd7bc5`. No code change.

## Why

In a Qwen3-4B-4bit prefill of 2101 tokens, `SdpaCausalFlashCoopmatBF16Qchunk8`
takes 17.4% of the GPU time of the run. The code selects it on every part, but
only G16S had been measured. The question was whether another kernel that
already exists is faster here.

## Result

GPU timestamps of the 35 attention calls of the prefill, one fresh process per
run, in the order of the table.

| Run | Kernel | Mean per call | Against the default |
|---|---|---:|---:|
| 1 | default, `Q_CHUNK=8` | 15.270 ms | |
| 2 | 16-panel (`QCHUNK=0`) | no data | |
| 3 | `REGSM=1` | 13.564 ms | -11.1% |
| 4 | Steel (`STEEL=1`) | 18.291 ms | +19.9% |
| 5 | default | 15.261 ms | |
| 6 | Steel | 18.126 ms | +18.8% |
| 7 | 16-panel | 18.539 ms | +21.5% |
| 8 | default | 15.246 ms | |

In run 2 the profiler got no memory for its query pool and recorded no times.
The generation itself finished.

- **The default is the fastest of the bit-identical kernels.** It stays.
- **Steel is slower here**, although it is 22% to 28% faster on G16S. It stays off.
- **`REGSM` is 11% faster per call** in one run, which is about 2% of the prefill
  GPU time of this model. Its output differs in the last bits, so it needs an
  accuracy check before it can become a default. It stays off.

The first 16 greedy tokens gave the same text in all runs.

## Limits

- This is a screen. The host was busy (load 9 at the start), so only GPU
  timestamps count. The three default runs agree within 0.2%.
- One model, one prompt length, one run of `REGSM`, one valid run of 16-panel.
- Timestamps are taken per call, so the times do not add up to tokens per second.

## Replay

    MLX_DISABLE_COMPILE=1 MLX_OMARCHY_GPU_PROFILE=p.jsonl MLX_OMARCHY_SDPA_FLASH_STEEL=1 \
      python scripts/profile_generate.py --model Qwen3-4B-4bit --raw-prompt --prompt "$P" --max-tokens 16 --markers m.jsonl
    python scripts/profile_analyze.py p.jsonl --markers m.jsonl --compute-h overlay/mlx/backend/omarchy/compute.h

`P` is `"the quick brown fox jumps over the lazy dog near the riverbank while the
morning sun rises over the hills and the birds sing "` repeated 84 times.
