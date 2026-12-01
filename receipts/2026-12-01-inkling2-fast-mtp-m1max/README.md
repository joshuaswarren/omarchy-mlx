# Inkling-2-Mini-4bit Fast DSpark MTP Verification Receipt (Apple M1 Max, G13C)

## Environment

- **Host:** `apple-m1-max-linux` (redacted)
- **OS:** Omarchy Linux (`aarch64`)
- **Chip / GPU:** Apple M1 Max (`G13C`)
- **Kernel:** `Linux 7.1.12-2-20261103.2-lab-ARCH #3 SMP PREEMPT_DYNAMIC aarch64`
- **Mesa / Vulkan driver:** `mesa 1:26.2.4-1` (packaged Honeykrisp / Borealis ICD `/usr/lib/omarchy-mlx/vulkan/honeykrisp_icd.aarch64.json`, git SHA `1650fc1a33`)
- **Branch / source commit:** `w9Q/inkling2-fast-mtp` (base `09f8dc124`, `mtp.py` blob `2e78dee`)
- **Target model:** `mlx-community/Inkling-2-Mini-4bit` (4-bit affine + NVFP4/MXFP8 MoE, Hugging Face snapshot `9c0e2960609ba7cb40daf92c6f7bf8ed56e1dd62`)
- **MTP draft weights:** `mtp.safetensors` (`sha256=7c3b651317f01f73bcf4e1dceba66ef8b7e1a1eac6bc171e882e690a4b10a1d2`)
- **Baseline wheel provenance (`scripts/mlx_provenance.py`, `verified: match`):**
  - `mlx-omarchy==0.32.4.dev202612011518+29dcc1a20`
  - `mlx/core.cpython-314-aarch64-linux-gnu.so`: `1b611ac52216026f7130b2bd4faa2db027748ffff85383c01098da1fbd33e1e7`
  - `mlx/lib/libmlx.so`: `deecd8206a3ebda3322eab1c320ddaaa49958485ea6e11e4dc7b73039ce56919`
- **Track A Wave 2 combo wheel provenance (`scripts/mlx_provenance.py`, `verified: match`):**
  - `mlx-omarchy==0.32.4.dev202612011744+b412bbe07`
  - `mlx/core.cpython-314-aarch64-linux-gnu.so`: `ade392b59becc1b75d17d571aa92599acdd92dd57d42ce785ce2141fb0925b4d`
  - `mlx/lib/libmlx.so`: `b452c787cafb97229233b71c424ca90bb7a13925d9ce6e92195af6e83035b98e`

## Benchmark Commands, Prompts, and Timing / Thermal Procedure

### Commands

```bash
# 1. Provenance verification
python scripts/mlx_provenance.py

# 2. Matched Plain vs Previous MTP vs Fast MTP (64 tokens greedy, 3 prompts) + L-scaling sweep
python -u bench_trackc_diag.py --max-tokens 64 --out diag-v4.json

# 3. Dispatch traces (0 CPU tensor dispatches)
for mode in draft_main draft_new_qb4 verify8; do
  MLX_OMARCHY_TRACE_DISPATCH=1 python -u bench_trackc_diag.py --trace "$mode"
done

# 4. Track A Wave 2 combo run + verify8 dispatch trace
python -u bench_trackc_diag.py --combo-only --max-tokens 64 --out diag-track-a-combo.json
MLX_OMARCHY_TRACE_DISPATCH=1 python -u bench_trackc_diag.py --trace verify8

# 5. Vulkan device reopen check
python -c '
import mlx.core as mx
a = mx.ones((4, 64), dtype=mx.bfloat16); b = mx.ones((64, 4), dtype=mx.bfloat16)
c = a @ b; mx.eval(c); mx.synchronize()
print(f"REOPEN_OK mx={mx.__version__} val={float(c[0,0].item())}")
'
```

### Prompts (chat-templated with `add_generation_prompt=True`, greedy `argmax`, `max_tokens=64`)

- **`chat` (52 prompt tokens):** `"Explain in clear technical detail how Apple Silicon unified memory, SIMD group reductions, and speculative decoding with multi-token prediction work together to speed up local LLM inference."`
- **`code` (250 prompt tokens):** `"Rewrite the following Python code so that every function has a docstring and type hints. Return the full code only.\n\n"` followed by `fib(n)` and `merge_sort(items)` Python implementations.
- **`eng` (70 prompt tokens):** Technical systems prompt on grouped quantized matrix-vector kernels for 128-expert MoE models on unified-memory GPUs.

### Timing and Thermal Procedure

- **Host quiescence:** Executed under an exclusive single-host GPU lock with `VK_ICD_FILENAMES` pinned to the packaged Honeykrisp ICD; foreign GPU activity verified quiescent (`FOREIGN-GPU-USED count=0`).
- **Warm-state & phase separation:** Weights are loaded and materialized (`mx.eval` + `mx.synchronize()`) before timing. Prompt prefill (including the first emitted token `out[0]` and initial `mtp.observe` + `stage_f_rnn`) is timed separately (`prefill_tok_s`) and strictly excluded from decode timing. Decode throughput is `(len(out) - 1) / decode_s` over the 63 generated post-prefill tokens with `mx.synchronize()` bounding each draft, verify, and rewind phase (medians reported).
- **`L`-scaling sweep:** Runs 1 warmup iteration followed by 4 timed iterations per `L in (1, 2, 4, 6, 8)` at `ctx=70` and `ctx=512`, restoring KV/conv state between repetitions and reporting the median ms/call.
- **Thermal steadiness:** All modes for each prompt run back-to-back in a single steady-state session on the same physical machine (plain decode step median remained stable at `186.0–189.2 ms/tok` across all 3 prompts, `<1.7%` spread).

## Matched Before / After on Baseline Wheel (`+29dcc1a20`, 64 tokens greedy)

| Prompt (len) | Mode | Prefill tok/s | Decode tok/s | Speedup vs Plain | Token IDs vs Plain | Mean Accepted / 7 | Draft med (ms) | Verify med (ms) |
|---|---|---:|---:|---:|---|---:|---:|---:|
| `chat` (52) | Plain greedy (`sha=edfcbd71f9bbd8ee`) | 47.8 | 5.35 | 1.00x | ref | — | — | — |
| `chat` (52) | Previous MTP (`main`, `gamma=7`) | — | 8.41 | 1.57x | **diverged** | 3.00 | 46.8 | 419.7 |
| `chat` (52) | Fast MTP (`bf16` fold, `row_sdpa`) | — | 10.90 | 2.04x | **64/64 identical** | 3.92 | 28.0 | 421.3 |
| `chat` (52) | Fast MTP (`q8` fold, `row_sdpa`) | — | 11.14 | 2.08x | **64/64 identical** | 3.92 | 18.4 | 421.9 |
| `chat` (52) | **Fast MTP (`q4` fold default, `row_sdpa`)** | — | **11.13** | **2.08x** | **64/64 identical** | **3.92** | **18.3** | **421.8** |
| `chat` (52) | Fast MTP (`q4` fold, `qb4` layers, `row_sdpa`) | — | 10.48 | 1.96x | **64/64 identical** | 3.57 | 12.6 | 422.3 |
| `code` (250) | Plain greedy (`sha=2c3efdb159679cb2`) | 64.1 | 5.27 | 1.00x | ref | — | — | — |
| `code` (250) | Previous MTP (`main`, `gamma=7`) | — | 10.24 | 1.94x | 64/64 identical | 3.85 | 47.9 | 422.5 |
| `code` (250) | **Fast MTP (`q4` fold default, `row_sdpa`)** | — | **10.83** | **2.05x** | **64/64 identical** | **3.85** | **18.9** | **425.4** |
| `eng` (70) | Plain greedy (`sha=4cc9fe38a971ba0a`) | 50.2 | 5.29 | 1.00x | ref | — | — | — |
| `eng` (70) | Previous MTP (`main`, `gamma=7`) | — | 6.96 | 1.31x | 64/64 identical | 2.15 | 44.8 | 417.4 |
| `eng` (70) | **Fast MTP (`q4` fold default, `row_sdpa`)** | — | **7.33** | **1.39x** | **64/64 identical** | **2.15** | **18.2** | **421.0** |
| `eng` (70) | Fast MTP (`q4` fold, `qb4` layers, `row_sdpa`) | — | 7.85 | 1.48x | **64/64 identical** | 2.32 | 12.8 | 421.1 |

### Gamma Sweep (`chat`, `q4` fold + `qb4` layers, `row_sdpa`)

- `gamma=3`: `9.49 tok/s` (`1.77x`), `ident=True`, `accept=2.20/3`, `draft=7.4 ms`, `verify=322.1 ms`
- `gamma=4`: `9.82 tok/s` (`1.84x`), `ident=True`, `accept=2.56/4`, `draft=9.1 ms`, `verify=348.9 ms`
- `gamma=5`: `9.73 tok/s` (`1.82x`), `ident=True`, `accept=2.77/5`, `draft=10.2 ms`, `verify=370.8 ms`
- `gamma=7`: `10.48 tok/s` (`1.96x`, `11.13 tok/s` at `qb0`), `ident=True`, `accept=3.57/7` (`3.92/7` at `qb0`)

## Verify `L`-Scaling Sweep (median ms/call, `eng`)

| Mode / Context | `L=1` | `L=2` | `L=4` | `L=6` | `L=8` |
|---|---:|---:|---:|---:|---:|
| Baseline (`+29dcc1a20`) `ctx70` (`row_sdpa`) | 186.9 | 280.7 | 319.0 | 370.3 | 416.1 |
| Baseline (`+29dcc1a20`) `ctx512` (`row_sdpa`) | 194.5 | 282.8 | 327.3 | 381.7 | 428.7 |
| Track A Wave 2 (`+b412bbe07`) `ctx70` (`row_sdpa`) | 86.0 | 143.2 | 171.6 | 212.4 | 246.5 |
| Track A Wave 2 (`+b412bbe07`) `ctx512` (`row_sdpa`) | 87.3 | 151.3 | 177.0 | 220.5 | 256.6 |

## Dispatch Trace Summary (`MLX_OMARCHY_TRACE_DISPATCH=1`, 0 CPU tensor dispatches)

- `draft` (`main`): **597 GPU dispatches** (`0` CPU)
- `draft` (Fast MTP `q4`/`qb4`): **257 GPU dispatches** (`0` CPU, **2.32x fewer**)
- `verify(L=8)` (baseline `+29dcc1a20`): **12,062 GPU dispatches** (`0` CPU)
- `verify(L=8)` (Track A Wave 2 `+b412bbe07`): **6,504 GPU dispatches** (`0` CPU)

## Track A Wave 2 Combo (`+b412bbe07`, 64 tokens greedy)

- `chat` (`gamma=5`, `q4`/`qb4`, `row_sdpa`): prefill `56.0 tok/s`, decode **`11.50 -> 16.43 tok/s`** (**`1.43x`** on top of Track A Wave 2, **`3.07x`** vs 5.35 baseline), **64/64 identical** (`sha=edfcbd71f9bbd8ee`), `draft=10.1 ms`, `verify=215.6 ms`
- `code` (`gamma=4`, `q4`/`qb4`, `row_sdpa`): prefill `63.7 tok/s`, decode **`11.29 -> 17.99 tok/s`** (**`1.59x`** on top of Track A Wave 2, **`3.41x`** vs 5.27 baseline), **64/64 identical** (`sha=2c3efdb159679cb2`), `draft=9.4 ms`, `verify=195.7 ms`

## Stability, Recovery, and Patch Matrix

- `GPU-TIMEOUTS before=0 after=0 delta=0`
- `FOREIGN-GPU-USED count=0`
- Vulkan device reopen: `REOPEN_OK mx=0.32.4.dev202612011518+29dcc1a20 val=64.0`
- Local CPU test matrix: fresh + idempotent `scripts/apply-mlx-lm-patches.sh` and `pytest tests/test_mlx_lm_inkling2_mtp.py tests/test_mlx_lm_inkling2_load.py` **8/8 passed** on both `mlx-lm 0.31.3` and `0.32` series.
