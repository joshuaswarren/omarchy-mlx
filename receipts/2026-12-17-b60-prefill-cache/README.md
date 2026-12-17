# Arc Pro B60: retain scratch until the last prefill chunk

Qwen3.8-9B-mlx-4Bit, Intel Arc Pro B60 (BMG G21), mlx-lm 0.31.3. A is the new default, B sets `MLX_OMARCHY_PREFILL_KEEP_CACHE=0`. The final clear before decode remains. Only the allocator cache lifetime changes, not the chunk schedule, attention shape or math.

| Prompt tokens | B median tok/s | A median tok/s | Change |
|---:|---:|---:|---:|
| 256 | 593.93 | 621.08 | +4.57% |
| 512 | 995.93 | 1026.21 | +3.04% |
| 2048 | 1407.57 | 1425.58 | +1.28% |

`abba.jsonl`: one warm A, then B A A B three times. One fresh process per leg; within it each length has a two-token warmup, followed by a fresh prompt cache and 16 greedy tokens. Measure N / time to first token; hash after timing. For each length **all 13 legs have identical SHA-256** for token IDs, every returned full-vocabulary log-probability tensor, and all 64 final cache arrays including recurrent state. All six A legs beat every B at each length. The +3% prefill bar clears at 256 and 512, not at 2048. No decode throughput claim. No GPU timeouts or other workloads observed on the card during the turn.

Profiling first: separate diagnostics build `57f49b7`, Coreglass xray on Vulkan timestamps and Xe shader stats. At 256, the small Intel S16 tail accounts for 12.3% of prefill GPU time (486 dispatches across two passes). Dropping tail alignment outright was rejected: at 1024 the same generated IDs hid changed log-probabilities and 55/64 changed state tensors. Instead reuse allocations between the main chunk and its tail. No pressure or peak-memory measurement.

Reproduction: run from the repo root with the patched 0.31.3 package and the benchmark model already installed. Both arms used the same release library `172679875` (`libmlx.so` SHA-256 `6de55fde15bb0300673d26fb2dba66c262494f6d40844e5161d67cfdb3ffd459`), with that build's experimental wide softmax disabled. Applied the Python change in an isolated package copy; verified `generate.py` byte-identical after applying the two installer patches in order. Hold exclusive access to the B60 for the entire series.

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
