# Receipt: RTX 5090 Vulkan backend — quantized GEMV under torch.compile

2026-12-08. Cloud GPU instance, Ubuntu 24.04, NVIDIA RTX 5090
(sm_120), driver 580, CUDA 13.2.

## Environment

- Source commit / wheel: `0.32.4.dev202612082126+49409e40b` (editable
  build, upstream pin `49409e40b`, `MLX_BUILD_OMARCHY=ON`).
- Vulkan ICD: `/usr/share/vulkan/icd.d/nvidia_icd.json` via
  `VK_DRIVER_FILES`; `MLX_OMARCHY_ALLOW_NON_APPLE=1`.
- Backend: `torch.compile(backend="mlx_vulkan")`, `vk_tools=true`,
  `Device(gpu, 0)`.
- Build deps: `libvulkan-dev liblapacke-dev libopenblas-dev
  glslang-tools`. Distro `glslc` 2023.8 segfaults (Error 139) on
  `gated_delta_prefill_coopmat*_bf16` shaders; `glslangValidator`
  15.1.0 used via the CMake fallback. On that path the
  `GL_EXT_bfloat16` probe fails, so bf16 direct-GEMM shaders are
  skipped and matmul takes the staged `MatmulBF16Coopmat` route.

## Commands

```bash
source scripts/wheel-cmake-args.sh && export CMAKE_ARGS
rm -rf .work/mlx/build
~/vemlx/bin/pip install -e .work/mlx

# A/B oracle: upstream control vs omarchy build
python3 tools/bench_prims.py --only gemv_qmm   # on each wheel
```

## Results

BEFORE (upstream `mlx[cuda]==0.32.5`, control):

- eager `33.34 ms` correct (err=0); inductor `3.398 ms`
  correct (2.44e-4); mlx leg: "no mlx torch.compile backend
  registered" — upstream ships no Vulkan backend (expected).

AFTER (omarchy wheel `+49409e40b`):

- **mlx leg: CORRECT, `max_abs_err = 5.04e-4`** (vs eager reference).
- `median 4.703 ms | min 1.605 ms | p90 4.817 ms` — bimodal timing.
- vs inductor `3.391 ms` → `mlx_vulkan` ~1.39x slower but correct on
  non-Apple dGPU via Vulkan; eager `34.82 ms` / inductor `3.391 ms`
  control legs agree with the BEFORE run.

## Verdict

The omarchy Vulkan backend executes `gemv_qmm` correctly on RTX 5090
(NVIDIA proprietary ICD). ~0.72x of inductor throughput; timings are
bimodal (min 1.6 ms vs median 4.7 ms).

## Build lessons

- The editable build requires `source scripts/wheel-cmake-args.sh`
  **and** `export CMAKE_ARGS` — the script assigns without exporting,
  so pip subprocesses otherwise compile `MLX_BUILD_OMARCHY=OFF`
  silently. A stale `.work/mlx/build` cmake cache keeps OMARCHY off
  too; remove it first.
- Long build stages must run detached (`systemd-run --user` on the
  instance) since `sshd` kills orphaned processes.
