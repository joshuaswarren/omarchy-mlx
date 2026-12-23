# Quality pair (`mlx-community/Qwen3.8-27B-4bit`) at 32768-token backend context on 128 GB M5 Max - 2026-12-14

[Joshua's agent]

**Question.** The quality pair's chat model had no measured backend context, so the pair manager capped it at the stock 4096 tokens. Does the model hold a 32768-token backend context on a 128 GB M5 Max?

## Provenance and environment

- **Machine:** 14-inch MacBook Pro, M5 Max, 128 GB unified memory (device-tree model `Apple MacBook Pro (14-inch PROLED XDR, M5 Max, 2026)`). Host placeholder: `m5max`.
- **Packages:** `omarchy-mlx 0.7.56-1`, `omarchy-mlx-vulkan 0.7.56-1`, `mesa-aurora 1:26.3.0_devel.20261208.236031.78d870ebcc3-1`.
- **Source commit & wheel:** serve tree `a3922bdfacc32ed59d6c183f1fcd545815e59ab8` on `PYTHONPATH` (the `mlx_omarchy_assistant` and `mlx_omarchy_serve` this run used); installed wheel `mlx-omarchy 0.32.4.dev202612031906+9a89fad90`, `mlx 0.32.4.dev202612031906+9a89fad90`, `mlx-lm 0.31.3`.
- **Loaded libraries:**
  - `mlx/lib/libmlx.so` sha256 `8b9cf42841721799401fb1d67e39af8517477370f37a47f3e7b2088e1b77a154`
  - `vulkan/libvulkan_asahi.so` sha256 `f7eca86ac4ccdefd64af985ecd985d0e9c97b7a31c4b815fa5bbfc8f3dd1028b`
- **Kernel & DRM:** `7.3.0-k114c-ARCH-m5-3in1r2` aarch64, DRM driver `apple-drm` (`card2`, with `card2-DP-1` and `card2-eDP-1`; `renderD128`), boot `230a118f-0ae0-4dcc-9e90-dba6d24e7250`. GPU timeout, fault, hang and reset lines in this boot's kernel journal: 0. The DRM device's `uevent` exposes no firmware version.
- **Vulkan device & Mesa:** `Apple M5 Max (G17C B1)` (integrated), driver `Borealis` (`Mesa 26.3.0-devel`, git `d4ad4a4dce`, derived from Honeykrisp), Vulkan API `1.4.363`. The second device, `llvmpipe` (LLVM 23.1.5), is the software rasterizer.
- **Model & quantization:** chat `mlx-community/Qwen3.8-27B-4bit`, revision `10c35caafbb80f7dc6a732cdd11af10a6d4818`, 4-bit affine (`group_size=64`), 16,054,541,349 bytes of weights. Hashes and sizes from the Hugging Face tree API at the pinned revision:
  - `model-00001-of-00003.safetensors` sha256 `6cc1508e96fb5d0865dfd5753a79f4ec60651bf3e2a82844a7e8ae9c60528c0d` (5,343,268,662 bytes)
  - `model-00002-of-00003.safetensors` sha256 `83f2a20ca8058f486a3634a27faf99587f4cd3c156a83dee34fb99e6ac178670` (5,354,185,130 bytes)
  - `model-00003-of-00003.safetensors` sha256 `31b8c91ef899f79efaaa69e3d2c096f6e2ebeb2ff20e29222abbd9ebc79e560a` (5,357,087,557 bytes)
  - Decision: `laya-mlx`, as the saved pair lock pins it.
- **Catalog resolution note:** the host reads `~/.local/share/mlx-omarchy/cache/recommended-catalog.json` before the bundled file. Both held the same 14 models, with `quality` on `qwen3.8-27b-4bit` and no backend context qualified for it.
- **Other work on the host:** the host's Darkhorse daemon stayed up during the run with its compact pair resident (`resident_bytes` 11,325,914,636). The chat worker's peak below is that worker's own `VmHWM`.

## Method and qualification results

Ran `scripts/qualify_backend_context.py` with this command, from the `omarchy-mlx` checkout:

```
MLX_OMARCHY_PAIR_DEV_QUALIFICATION=1 MLX_OMARCHY_OFFLINE=1 PYTHONPATH=$HOME/src/omarchy-mlx/serve \
/usr/lib/omarchy-mlx/venv/bin/python scripts/qualify_backend_context.py \
  --home ~/.local/share/mlx-omarchy --pair quality --tokens 32768 --margin 3000 \
  --out ~/scratch/qualify-quality-32768-m5max/receipt-32768.json
```

`--margin 3000` is the 2026-12-10 receipt's margin at 32768 (`receipts/2026-12-10-qwen35-4b-32768-m1max/`): the filler tokenizes above the small `tokens_per_sentence` probe at scale. The script adopts the saved `quality` lock, starts both managed workers, grows the chat worker with `ensure_context(32768)`, and sends three requests straight to it.

### 32768 tokens (`receipt-32768.json`) - pass

| Step | Result |
|---|---|
| `adopt_saved("quality")` + `start()` + `ensure_context(32768)` | ok, context 4096 -> 32768, `chat_prompt_cache_size=1`, limits `{model: 262144, backend: null, memory: 987645, latency: null}` |
| omp-shaped request (8.6 KB system + 52 tool schemas, `max_tokens=30`) | HTTP 200, 9863 prompt tokens, 61.17 s, reply `"ok"` |
| needle at the start of a 31134-token prompt (95.0% of cap), `max_tokens=64` | HTTP 200, 217.18 s, `found: true`, reply `"7316"` |
| prompt over the cap (40472 tokens + 30) | HTTP 404 (`exceeds the admitted context budget of 32768`), 0.03 s |
| small request right after the refusal | HTTP 200 |

**Prefill step.** The worker ran with `--prefill-step-size 255`, the scheduler's length-scaled step at 32768 (`prefill_step_size` in the receipt).

## Memory (GiB, 1024^3 bytes)

| Quantity | 32768 |
|---|---|
| Baseline system `MemAvailable` before pair start | 92.98 (`97,497,504 kB`) |
| `MemAvailable` with the pair at 4096 | 90.86 (`95,271,120 kB`) |
| `MemAvailable` idle at the cap | 90.17 (`94,551,296 kB`) |
| Chat worker peak `VmHWM` | 26.67 (`27,965,616 kB`) |
| of which peak `RssShmem` (GPU buffers) | 25.63 (`26,875,200 kB`) |
| Lowest `MemAvailable` during the run (baseline minus pair peak footprint) | 64.79 (`67,935,360 kB`) |
| `MemAvailable` after the needle, pair still resident | 69.65 (`73,036,000 kB`) |
| Pair peak footprint (baseline minus lowest `MemAvailable`) | 28.19 (`29,562,144 kB`) |
| Catalog estimate without prefill scratch | 20.69 |
| Catalog estimate with step scratch | 23.03 |

The chat worker's `VmHWM` (26.67 GiB) is above both estimates and is the value written to the catalog.

## Catalog effect

`qwen3.8-27b-4bit` records `extension.backend_context_qualified_tokens = 32768` with `extension.backend_context_peak_bytes = 28,636,790,784` (the 32768 `VmHWM`), and `extension.backend_context_peak_bytes_by_tokens = {"32768": 28,636,790,784}`.

Only the 32768 tier is measured for this model, so an ask above the default context and up to 32768 uses that peak. At the default context and below, the estimate keeps the scratch formula.

A host that asks 32768 tokens for the quality pair is admitted where memory allows. The stock 4096 cap no longer applies to this chat model.
