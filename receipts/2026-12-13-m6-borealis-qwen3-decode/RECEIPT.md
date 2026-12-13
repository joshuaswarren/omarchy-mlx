# Stock M6 Borealis iGPU decode vs CPU SME2 baseline (Joshua #11861)

- Host: `m6-host` (Apple M6, `Apple M6 (G18G B1)`, 30 GiB RAM), kernel `7.3.0-m6-union+`
- Driver: `Borealis Mesa 26.3.0-devel (git-6f9c4c547a)` via packaged honeykrisp ICD (`/usr/lib/omarchy-mlx/vulkan/honeykrisp_icd.aarch64.json`); mlx-omarchy wheel `0.32.4.dev202612011913+b44f59d0c` + mlx-lm 0.32.2 in `~/venv-q4bench`
- GPU bound by kernel per-client GEM ledger: aurora `client_mem_limit_pct` default 50% ≈ 15.0 GB committed. No runtime knob on this build (`/sys/module/aurora/parameters` lacks `mem_limit_pct`; `gpu_mem_limit_pct` attr absent). Raising needs karg/boot change (not done — zero-downtime rule).
- Harness: `mlx_lm benchmark --model <repo> -p 512 -g 128 -n 3`, batch 1; numbers = avg of 3 trials. Logs on host: `~/q3-8b-bench.log`, `~/q3-14b-bench.log`, `~/q3-30b-bench.log`, `~/gptoss-bench.log`, `~/q15moe-bench.log`
- CPU SME2 baseline (same host, llama.cpp KleidiAI build 1579b0254, t12, llama-bench): pp512 63.20 ±1.16, tg128 17.38 ±0.34 t/s on Qwen4-35B-A3B iq2xs.

## Results

| model | quant | peak GPU mem | pp512 t/s | tg128 t/s | vs 17.38 CPU |
|---|---|---|---|---|---|
| mlx-community/Qwen3-8B-4bit (snap 545dc425, index sha 3fb25463) | 4bit g64 | 6.0 GB | 93.03 | **23.01** | **+32%** |
| mlx-community/Qwen3-14B-4bit | 4bit | 10.4 GB | 50.20 | 13.65 | -21% |
| mlx-community/Qwen1.5-MoE-A2.7B-Chat-4bit | 4bit | 9.3 GB | 136.05 | 1.57 | -91% |
| mlx-community/gpt-oss-20b-MXFP4-Q8 | mxfp4+q8 | 12.9 GB | 13.75 | 0.93 | -95% |
| mlx-community/Qwen3-30B-A3B-3bit | 3bit g64 | 14.7 GB | 13.78 | 0.77 | -96% |

## Findings

1. **Verified win**: dense Qwen3-8B-4bit decodes at 23.01 t/s on the stock Borealis iGPU — 32% over the CPU SME2 baseline, zero eGPU, headroom to spare (6.0 GB peak of ~15 GB cap).
2. **MoE decode is pathologically slow on Borealis regardless of size or cap pressure**: 2.7B-active MoE at 1.57 t/s with 9.3 GB peak (no ENOMEM), gpt-oss-20b at 0.93 t/s with zero GEM failures (12.9 GB peak). Qwen3-30B-A3B additionally thrashed the cap (47 `DRM_IOCTL_ASAHI_GEM_CREATE` ENOMEM retries). MoE prefill is fine (136 t/s on the 2.7B) — the single-token expert gather/scatter path is the bottleneck.
3. **Qwen4-35B-A3B cannot run on stock M6 iGPU**: smallest text-only quant = 24.3 GB (3bit-text) > 15.0 GB client cap; 4bit = 32.2 GB. The `qwen4_moe`→`qwen4_exp` port into venv-q4bench works (classes resolve, checkpoint sanitize fixed for `model.vision_tower` keys), load fails at `vkAllocateMemory` ~15.0 GB.
4. `HK_SYSMEM` (bytes) does raise the advertised Vulkan heap (verified 20/26.5 GB via device_info) but the kernel committed-accounting cap still refuses BOs — the ledger, not the heap, is the gate.

## Not tested

- Qwen4-35B-A3B decode itself (blocked, needs `aurora.client_mem_limit_pct` raise at next approved reboot).
- ANE-offloaded expert path (wAX `hybrid40.py` is component-level only).
