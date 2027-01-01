# M6 mini: hardware video decode and GPU Compute AI (G42)

Apple M6 Mac mini (`j873g`, `t8152`, integrated G18G B1), January 1, 2027. Both configured OS endpoints returned the same Omarchy boot; neither provided a macOS measurement. No OS switch was made.

| Category | Omarchy | Same-mini macOS | Target | Result |
|---|---|---|---:|---|
| HW Video Decode (Energy Efficiency track) | VA-API blocked before timing; no bound AVD driver | No VideoToolbox capture | ≥278.8% | Unscored |
| GPU Compute AI | Vulkan: **571.33 tok/s** pp512; **21.14 tok/s** tg128 | No Metal capture | ≥101.3% | Unscored |

The video target is for decode throughput (frames/s), not watts, joules or frames per joule. For each category, the [Mac Lab runbook](../../docs/parity-benchmark-runbooks.md) scores the geometric mean of the two Omarchy/macOS throughput ratios, multiplied by 100. Apply the target to the unrounded score. An unavailable backend or missing denominator is neither a zero nor a measured failure.

## Hardware video decode

The T8152 AVD codec was present in the device tree but unbound on Linux `7.3.0-m6-union+`. There were no `/dev/video*` or `/dev/media*` nodes, and `modinfo apple-avd` found no module for the running kernel. FFmpeg was `n9.1` (package `2:9.1-2`). No software decode was timed. This matches the [December 28 initialization failure](https://github.com/joshuaswarren/omarchy-mlx/blob/e3e16f06d/receipts/2026-12-28-m6-vaapi-vidodecode-parity/README.md), which ended before a timed frame and used a different clip set. The chart comparison uses the same pinned H.264 1080p and HEVC 4K clips on both boots, requires hardware output surfaces, and counts every frame.

## GPU Compute AI: Linux-only run

| Workload | Mean tok/s | Sample SD tok/s | Raw record |
|---|---:|---:|---|
| 512-token prompt (pp512) | 571.331685 | 1.416765 | [llama-bench JSONL](llama-vulkan-pp512.jsonl) |
| 128-token generation (tg128) | 21.140433 | 0.516245 | [llama-bench JSONL](llama-vulkan-tg128.jsonl) |

The source for the benchmark binary was llama.cpp `b12651` (`f5e6915c2`). The runs used the pinned Linux arm64 Vulkan archive (SHA-256 `138f97d9d448b7a55c4b839366bba6e2ac7fba634f9160c9a4775a2051a1c7cb`) and SmolLM3 3B `Q4_K_M` GGUF (SHA-256 `8334b850b7bd46238c16b0c550df2138f0889bf433809008cc17a8b05761863e`), with five samples per workload. Workload reference: [bench-4 manifest](https://github.com/omacom/omarchy-maclab/blob/a4dad465fb9ff4572f5d8586186ed2598dfa86dd/internal/agent/tests/bench/sets/bench-4.json).

```sh
export VK_DRIVER_FILES=/usr/share/vulkan/icd.d/asahi_icd.aarch64.json
timeout -k 5 600 llama-b12651/llama-bench -m SmolLM3-Q4_K_M.gguf -p 512 -n 0 -ngl 999 -t 4 --poll 0 -fa 1 -o jsonl -v
timeout -k 5 600 llama-b12651/llama-bench -m SmolLM3-Q4_K_M.gguf -p 0 -n 128 -ngl 999 -t 4 --poll 0 -fa 1 -o jsonl -v
```

The ICD selection restricted the run to the system's integrated GPU driver. On both invocations the verbose trace reported `ggml_vulkan: 0 = Apple M6 (G18G B1) (Borealis)` and `load_tensors: offloaded 37/37 layers to GPU`. Vulkan API `1.4.370`, Borealis Mesa `27.0.0-devel` (`b55088aa4e`); Linux `7.3.0-m6-union+`, booted-kernel notes SHA-256 `e0893a3609a5900640c652e1068c9953e60fe26042b74d716b8d18129a39703d`. Firmware version unknown. Both timings ran under the host GPU lock. The profile was `balanced`; the highest post-run thermal zone was 47.562 °C. No pre-run temperature was captured. A post-run `vulkaninfo --summary` reopened the same integrated device and driver on the unchanged boot. This was a direct `llama-bench` run, not a scored Mac Lab pair.
