# Arc Pro B60: retain scratch until the last prefill chunk

Qwen3.8-9B-mlx-4Bit, Intel Arc Pro B60 (BMG G21). A retains scratch between chunks; B sets `MLX_OMARCHY_PREFILL_KEEP_CACHE=0`. The final clear before decode remains. Only the allocator cache lifetime changes, not the chunk schedule, attention shape or math.

**Correction:** the original receipt named the installer pin (0.31.3), not the measured package (0.32.0). The original installer enabled B60 only on 0.31.3. The corrected installer enables B60 only on the 0.32 series and leaves the 0.31.3 G17C default intact.

## Installer verification

Same protocol and library as below, with `MLX_OMARCHY_SOFTMAX_SG_WIDE=1` in both arms. Rates are prompt tokens / median TTFT in seconds, B → A. Only 0.32.0 at 256 clears +3% on this rerun.

| mlx-lm | 256 | 512 | 2048 |
|---|---:|---:|---:|
| 0.31.3 | 460.94 → 472.66 (+2.54%) | 772.84 → 786.22 (+1.73%) | 1282.03 → 1283.78 (+0.14%) |
| 0.32.0 | 593.52 → 622.76 (+4.93%) | 996.52 → 1024.98 (+2.86%) | 1406.74 → 1423.33 (+1.18%) |

Each series separately matched IDs, full scores and cache hashes on all 39 measurements. No GPU timeouts or competing card use. Compare within a version, not across them.

- `abba-0313.jsonl`: installer at `8fd7e79f99`, `generate.py` SHA-256 `7dddcbee1874f38189768e37729b33b6180aebad4668a2ca9f5ce5a1ed729b99`. A was the old default; to replay with the corrected installer set `MLX_OMARCHY_PREFILL_KEEP_CACHE=1` on A.
- `abba-0320.jsonl`: corrected installer, `generate.py` SHA-256 `50fd5c2a3da3c8c5eda9014dba56eae3d6b9c0031330cdb34d3f914833a89dc6`. A is the default.

## Original 0.32.0 overlay

The overlay's `mlx_lm/_version.py` reports 0.32.0 and its `generate.py` SHA-256 is `ec41d8673adc8abfea03061f1e4df4ef33574e6f155996e28404daef5f14dcd2`.

| Prompt tokens | B median tok/s | A median tok/s | Change |
|---:|---:|---:|---:|
| 256 | 593.93 | 621.08 | +4.57% |
| 512 | 995.93 | 1026.21 | +3.04% |
| 2048 | 1407.57 | 1425.58 | +1.28% |

`abba.jsonl`: one warm A, then B A A B three times. One fresh process per leg; within it each length has a two-token warmup, followed by a fresh prompt cache and 16 greedy tokens. Measure N / time to first token; hash after timing. For each length **all 13 legs have identical SHA-256** for token IDs, every returned full-vocabulary log-probability tensor, and all 64 final cache arrays including recurrent state. All six A legs beat every B at each length. The +3% prefill bar clears at 256 and 512, not at 2048. No decode throughput claim. No GPU timeouts or other workloads observed on the card during the turn.

Profiling first: separate diagnostics build `57f49b7`, Coreglass xray on Vulkan timestamps and Xe shader stats. At 256, the small Intel S16 tail accounts for 12.3% of prefill GPU time (486 dispatches across two passes). Dropping tail alignment outright was rejected: at 1024 the same generated IDs hid changed log-probabilities and 55/64 changed state tensors. Instead reuse allocations between the main chunk and its tail. No pressure or peak-memory measurement.

Reproduction: run from the repo root with patched 0.32.0 and the benchmark model already installed. Both arms used the same release library `172679875` (`libmlx.so` SHA-256 `6de55fde15bb0300673d26fb2dba66c262494f6d40844e5161d67cfdb3ffd459`), with that build's experimental wide softmax disabled. The measured overlay applied the cache patches by hand before the installer supported this series. Hold exclusive access to the B60 for the entire series.

```sh
export VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/intel_icd.json
export MLX_OMARCHY_FOREIGN_ICD=$VK_ICD_FILENAMES MLX_DISABLE_COMPILE=1 MLX_OMARCHY_SOFTMAX_SG_WIDE=0
export PYTHONPATH=$PWD/scripts:$PWD/receipts/2026-12-17-b60-prefill-tail-align
for arm in A B A A B B A A B B A A B; do
  unset MLX_OMARCHY_PREFILL_KEEP_CACHE
  if [ "$arm" = B ]; then export MLX_OMARCHY_PREFILL_KEEP_CACHE=0; fi
  python receipts/2026-12-17-b60-prefill-cache/leg.py "$arm" "$MODEL" 256 512 2048 || exit 1
done
```
