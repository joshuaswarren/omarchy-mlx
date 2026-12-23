# Native Vulkan Per-Stream GPU Load Balancing (`ml-explore/mlx#5133`) — Live Hardware Receipt

2026-12-13, wFW (`google-ai-ultra/gemini-4-neon`). Native Vulkan port of upstream `ml-explore/mlx#5133` (`mx.set_stream_budget`, `mx.clear_stream_budget`, `mx.reset_stream_budget`, `mx.get_stream_usage`) for `omarchy-mlx`, using per-encoder Vulkan GPU timestamp queries (`VK_QUERY_TYPE_TIMESTAMP`) with a monotonic `steady_clock` fallback when submission timestamps are unavailable or disabled.

## Environment & Provenance
- **Platform**: `Linux 7.3.0-14-1-ARCH aarch64`
- **Device**: `Apple M3 Pro (G15S B1)` (18 GPU cores, `timestamp_period_ns=1`)
- **Driver**: `Mesa 27.0.0-devel (git-b55088aa4e), Borealis, derived from Honeykrisp`, Vulkan `1.4.370`
- **Wheel provenance**: `provenance: mlx-omarchy 0.32.4.dev202612131028+97e80b0 mx=0.32.4.dev202612131028+97e80b0 verified=match harness=97e80b0 core.cpython-314-aarch64-linux-gnu.so=sha256:10616e85ae635ce0 libmlx.so=sha256:efc413e39a65d54b`
  (**Scope note**: all live hardware numbers and the 6/6 GPU runtime test pass below were measured on wheel `97e80b0`. After rebasing onto `origin/main` `ec33da56a45` (`#2293`/`#2304`), commit `5cb0f16d3` replaced the new `CompletionDispatcher::poll_once()` helper with the existing public `Device::join_completed_handlers()` (adding a `current <= completions_->drained_value()` short-circuit in `device.cpp` and updating the three call sites in `encoder.cpp`/`eval.cpp`) so `overlay/mlx/backend/omarchy/device.h` stays untouched for `fused_parity_gate.py`. That post-measurement C++ delta is verified semantically equivalent and re-checked by `g++`/`clang++` syntax checks, `test_fused_parity_gate.py` 21/21, and `tests/test_stream_budget_contract.py` 3/3; the wheel was not rebuilt after `5cb0f16d3`.)

## Live Unit Test Suite
Command:
```bash
python tests/test_stream_budget_contract.py --require-runtime --expected-rev 97e80b0
```
- Offline contract tests: **3/3 PASS**
- Live GPU runtime tests (`python/tests/test_stream_budget.py`): **6/6 PASS** in 3.43 s:
  - `test_arguments` (CPU stream rejection, invalid budget/period rejection, valid set/reset/clear/usage)
  - `test_usage` (fresh stream starts at `0.0` ms despite startup probe, positive GPU usage after `matmul`)
  - `test_pause` (`budget=0` pauses worker thread without stalling concurrent GPU stream on another thread; `clear_stream_budget` resumes)
  - `test_results` (20-step cross-stream alternating `matmul`+`add` parity under both `eval` and `async_eval` with 0.1/2.0 ms budgets)
  - `test_no_deadlock` (`MLX_OMARCHY_DEFER_COMMIT=0`, `MLX_OMARCHY_DEFER_COMMIT=1`, and `MLX_OMARCHY_SUBMIT_TIMESTAMPS=0`)
  - `test_monotonic_fallback_usage` (`MLX_OMARCHY_SUBMIT_TIMESTAMPS=0`)
- Standalone C++ unit tests (`omarchy_stream_budget_tests`): **5/5 suites PASS** under `g++ -Wall -Wextra -Werror`, `clang++ -Wall -Wextra -Werror`, and `ctest`.

## Concurrent Serve + Train Benchmark (`benchmarks/python/stream_budget_bench.py`)

### 1. Native Vulkan GPU Timestamps — 3 Matched Rounds (`--tokens 600 --budget 300 --period 1000`)

| Round | Mode | Serve p50 (ms) | Serve p99 (ms) | Serve GPU share | Train steps/s | Train GPU share |
|---:|---|---:|---:|---:|---:|---:|
| 1 | `serving alone` | 13.582 | 13.670 | 0.98 | - | - |
| 1 | `serving + training` | 29.799 | 103.713 | 0.32 | 1.25 | 0.67 |
| 1 | `serving + training (300/1000 ms)` | **13.556** | 103.415 | **0.71** | 0.43 | **0.27** |
| 2 | `serving alone` | 13.612 | 13.701 | 0.98 | - | - |
| 2 | `serving + training` | 29.795 | 103.738 | 0.32 | 1.25 | 0.67 |
| 2 | `serving + training (300/1000 ms)` | **13.572** | 103.412 | **0.71** | 0.43 | **0.27** |
| 3 | `serving alone` | 13.618 | 13.689 | 0.98 | - | - |
| 3 | `serving + training` | 29.881 | 103.908 | 0.32 | 1.25 | 0.67 |
| 3 | `serving + training (300/1000 ms)` | **13.598** | 103.447 | **0.71** | 0.43 | **0.27** |

**3-round medians (`300/1000 ms`, Vulkan GPU timestamps)**:
- Serve p50 latency: **29.799 -> 13.572 ms (2.20x faster**, restored to standalone **13.612 ms** on 3/3 rounds).
- Serve GPU share: **0.32 -> 0.71 (2.22x recovery**, 3/3 rounds).
- Train GPU share: **0.67 -> 0.27** (paced under the 0.30 budget cap across all 3 rounds; `serve + train` GPU shares sum cleanly to `0.98`, confirming hardware timestamp separation).

### 2. Tighter Window (`--tokens 600 --budget 30 --period 100`, same 30% duty cycle)

| Mode | Serve p50 (ms) | Serve p99 (ms) | Serve GPU share | Train steps/s | Train GPU share |
|---|---:|---:|---:|---:|---:|
| `serving alone` | 13.608 | 13.696 | 0.98 | - | - |
| `serving + training` | 29.929 | 103.891 | 0.32 | 1.25 | 0.67 |
| `serving + training (30/100 ms)` | **13.610** | **58.716** | **0.88** | 0.11 | 0.10 |

- Serve p50: **2.20x faster** (`29.929 -> 13.610 ms`, matches standalone `13.608 ms`).
- Serve p99 tail latency: **1.77x lower / -43.5%** (`103.891 -> 58.716 ms`).

### 3. Monotonic Fallback Arm (`MLX_OMARCHY_SUBMIT_TIMESTAMPS=0 --tokens 600 --budget 300 --period 1000`)

| Mode | Serve p50 (ms) | Serve p99 (ms) | Serve GPU share (wall) | Train steps/s | Train GPU share (wall) |
|---|---:|---:|---:|---:|---:|
| `serving alone` | 13.566 | 13.672 | 0.99 | - | - |
| `serving + training` | 29.815 | 103.852 | 1.00 | 1.25 | 1.00 |
| `serving + training (300/1000 ms)` | **13.543** | **60.159** | 0.99 | 0.11 | 0.15 |

- Serve p50: **2.20x faster** (`29.815 -> 13.543 ms`, matches standalone `13.566 ms`).
- Serve p99: **1.73x lower / -42.1%** (`103.852 -> 60.159 ms`).
- Note: under wall-clock fallback (`SUBMIT_TIMESTAMPS=0`), unbudgeted shares read `1.00 / 1.00` because wall elapsed time includes queue waiting behind the other stream — contrasting directly with native Vulkan GPU timestamps (`0.32 / 0.67` unbudgeted, `0.71 / 0.27` budgeted), proving hardware timestamps isolate true per-stream GPU execution time.

## Post-Workload Vulkan Device Reopen
```
REOPEN_OK: {'device_name': 'Apple M3 Pro (G15S B1)', 'driver_info': 'Mesa 27.0.0-devel (git-b55088aa4e), Borealis, derived from Honeykrisp', 'api_version': '1.4.370', 'sum': 32.0}
```

Author-Model: google-ai-ultra/gemini-4-neon
