# Compact pair (`mlx-community/Qwen3.5-4B-MLX-4bit`) at 32768-token backend context on 64 GB M1 Max - 2026-12-10

[Joshua's agent]

**Question.** `mlx-community/Qwen3.5-4B-MLX-4bit` (Apache-2.0, revision `32f3e8ecf65426fc3306969496342d504bfa13f3`, 3.03 GB weights, 8/32 full-attention layers, 32,768 B/token KV cache) was previously qualified at 8192 tokens on a 16 GB 13-inch M1 with a 6.42 GiB measured peak (`receipts/2026-11-26-qwen35-4b-8192-16gb/`). That 8192 cap makes `compact` admit at most 8192 context tokens while a fresh omp-shaped prompt already measures ~9.9k tokens, so every real turn falls back off the GPU. Does the same pinned model pass managed pair startup, HTTP generation, omp-shaped prompts, needle recall, and over-cap refusal at 16384 and 32768 tokens on a 64 GB 16-inch M1 Max, and what are the measured peaks?

## Provenance and environment

- **Machine:** 16-inch MacBook Pro M1 Max, 64 GB unified memory (`apple,j316c`, `apple,t6001`, `apple,arm-platform`).
- **Source commit & wheel:** installed packages `omarchy-mlx 0.7.54rc3-2`, `omarchy-mlx-vulkan 0.7.54rc3-1`, `mesa-aurora 1:26.3.0_devel.20261201.234660.a47a8a6766b-1`; installed wheel `mlx-omarchy 0.32.4.dev202612052121+6d50a472c`, `mlx 0.32.4.dev202612010628+a87af56e5`, `mlx-lm 0.1.dev1+gf8160ea4b` (development builds; the pin guards were overridden explicitly with `MLX_OMARCHY_ALLOW_UNPINNED_MLXLM=1` and `MLX_OMARCHY_ALLOW_SERVE_DRIFT=1`). Staged `serve/` + `scripts/qualify_backend_context.py` from this PR branch via `PYTHONPATH` (`catalog.json` carried `backend_context_qualified_tokens=32768` with no recorded peak during the qualification runs).
- **Catalog resolution note:** the host's `~/.local/share/mlx-omarchy/cache/recommended-catalog.json` was a stale 2026-11-16 snapshot that predates the compact pair's `qwen3.5-4b-mlx-4bit` switch; `load_catalog` prefers the cache over the bundled catalog, so a first run resolved `compact` to `qwen3-4b-instruct-2507-4bit` and was discarded. The stale cache file and the saved `pair-locks/compact.json` were moved aside before the recorded runs so `setup()` resolved the staged bundled catalog; both were restored afterwards.
- **Loaded libraries:**
  - `mlx/lib/libmlx.so` sha256 `0ac9b8e9fd56cc40...`
  - `vulkan/libvulkan_asahi.so` sha256 `e3f6055c09811d5...`
- **Kernel & DRM:** `7.3.0-2-20261110.1-lab-ARCH #2 SMP PREEMPT_DYNAMIC Thu Nov 12 03:29:12 UTC 2026 aarch64`, DRM driver `aurora`, boot `29d59f27-2815-48b5-b3a6-52fa71241dd3`.
- **Vulkan device & Mesa:** `Apple M1 Max (G13C C0)` (integrated), driver `Borealis` (`Mesa 26.3.0-devel`, derived from Honeykrisp), Vulkan API `1.4.363`.
- **Model & quantization hashes:**
  - Chat: `mlx-community/Qwen3.5-4B-MLX-4bit`, revision `32f3e8ecf65426fc3306969496342d504bfa13f3`, 4-bit affine (`group_size=64`), `model.safetensors` sha256 `5fb9acd0246866381cf8c5c354c6db1019f6498eec4ccb4f5edcc71ffeacb2db`, `config.json` sha256 `f3efc81b2ea8d96a45301037d3ccccbcccdef44a961845c87f286aaddbc6eaaa` (identical pins and hashes to the 2026-11-26 receipt).
  - Decision: `laya-mlx` (`convaiinnovations/laya`, revision `55cf4c4ebb4ebe31b2550e8bdf3bd21b99753851`).

## Method and qualification results

Ran `scripts/qualify_backend_context.py` on the Apple iGPU (`dmesg` GPU timeout/fault/hang/reset count 0 before and after both runs). Other GPU work on the host ran on a different physical device (an Intel Arc B60 eGPU on the `xe` driver); the Apple iGPU held only the display compositor. The script prepares `compact` (`qwen3.5-4b-mlx-4bit` + `laya-mlx`) at 4096, starts both managed workers, calls `ensure_context(N)` with `MLX_OMARCHY_PAIR_DEV_QUALIFICATION=1`, and sends the four HTTP requests directly to the chat worker while sampling system `MemAvailable` and worker RSS every 0.5 s. `MLX_OMARCHY_OFFLINE=1` was set; both pinned snapshots were pre-fetched to the local cache.

The script's `--margin` was raised for both runs (3000 at 32768, 1600 at 16384): the harness sizes the needle prompt from a small `tokens_per_sentence` probe (25.0) but the filler tokenizes at ~26.5 per sentence at scale, and the default margin overshot the cap on a first attempt — which the worker refused correctly with HTTP 404. With the tuned margins the needle prompts land at 91.5-95% of the cap.

### 32768 tokens (`receipt-32768.json`) — pass

| Step | Result |
|---|---|
| `setup("compact", 4096)` + `start()` + `ensure_context(32768)` | ok, context 4096 -> 32768, `chat_prompt_cache_size=1`, limits `{model: 262144, backend: 32768, memory: 1048576, latency: null}` |
| omp-shaped request (8.6 KB system + 52 tool schemas, `max_tokens=30`) | HTTP 200, 9863 prompt tokens, 22.43 s, reply `"Ok."` |
| needle at the start of a 31134-token prompt (95% of cap), `max_tokens=64` | HTTP 200, 107.19 s, `found: true`, reply `"7316"` |
| prompt over the cap (40472 tokens + 30) | HTTP 404 (`exceeds the admitted context budget of 32768`), 0.06 s |
| small request right after the refusal | HTTP 200 |

### 16384 tokens (`receipt-16384.json`) — pass

| Step | Result |
|---|---|
| `ensure_context(16384)` | ok, limits `{model: 262144, backend: 32768, memory: 1048576, latency: null}` |
| omp-shaped request | HTTP 200, 9863 prompt tokens, 21.35 s, reply `"ok"` |
| needle at the start of a 14999-token prompt (91.5% of cap) | HTTP 200, 36.22 s, `found: true`, reply `"7316"` |
| prompt over the cap | HTTP 404 (`exceeds the admitted context budget of 16384`), 0.03 s |
| small request right after the refusal | HTTP 200 |

**Prefill step.** The worker ran with `--prefill-step-size 255` at 32768 (511 at 16384), the scheduler's length-scaled step (`prefill_step_size` in the receipts).

## Memory (GiB, 1024^3 bytes)

| Quantity | 16384 | 32768 |
|---|---|---|
| Baseline system `MemAvailable` before pair start | 47.80 | 44.49 |
| Chat worker peak `VmHWM` | 7.09 (`7,435,824 kB`) | 8.14 (`8,531,632 kB`) |
| of which peak `RssShmem` (GPU buffers) | — | 7.55 (`7,917,952 kB`) |
| Lowest `MemAvailable` during the run | 39.80 (`41,735,600 kB`) | 39.31 (`41,215,760 kB`) |
| `MemAvailable` after the run | 42.84 (`44,920,832 kB`) | 42.12 (`44,162,960 kB`) |
| Pair peak footprint (baseline minus lowest `MemAvailable`) | 7.99 (`8,378,544 kB`) | 5.19 (`5,442,048 kB`) |
| Catalog estimate without prefill scratch | 4.33 | 4.83 |
| Catalog estimate with step scratch | 6.71 | 7.16 |

The lowest `MemAvailable` figures are the recorded pair-peak samples (baseline minus `pair_peak_footprint_kb`); the after-run sample recovered to 42.12 GiB at 32768. The 32768 pair-footprint sample landed between prefill bursts, so `worker_peak_rss` (8.14 GiB) is the binding recorded peak and is the value written to the catalog. The measured peaks scale with the tiny 32 KB/token KV (32768 tokens of KV = 1 GiB): even the 32768 peak leaves a 16 GB host workable in principle — the atomic memory admission, not the backend cap, is what gates small hosts.

## Catalog effect

`qwen3.5-4b-mlx-4bit` records `extension.backend_context_qualified_tokens = 32768` with `extension.backend_context_peak_bytes = 8,736,391,168` (the 32768 `VmHWM`, also the fallback above all tiers). `extension.backend_context_peak_bytes_by_tokens` records the measured per-tier peaks `{8192: 6,891,110,400, 16384: 7,614,283,776, 32768: 8,736,391,168}` — the existing 2026-11-26 8192 measurement stays the smallest tier so an 11 GiB host still admits 8192 — and `backend_context_receipts_by_tokens` names each tier's receipt, so `chat_estimate` charges each reservation its own measured peak instead of one flat number. A ~10-22k-token omp turn now admits inside the GPU pair instead of falling back; contexts still binary-search against live `MemAvailable`, the desktop reserve, and the decision worker, so tighter hosts admit smaller contexts under the same measured peaks.
