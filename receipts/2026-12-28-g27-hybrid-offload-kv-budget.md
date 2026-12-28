# 2026-12-28 — G27: hybrid offload + zero-OOM KV sizing on small discrete heaps

Software change and its checks. No tok/s numbers are claimed: the 6 GB card
leg did not run (see "6 GB card leg").

## What changed

- **Hybrid weight residency** (`MLX_OMARCHY_HYBRID_OFFLOAD=1`).
  `inference_weights.h` gains `hybrid_offload_enabled()`,
  `hybrid_kv_reserve_bytes()` (`MLX_OMARCHY_HYBRID_KV_RESERVE_BYTES`,
  default 1 GiB) and `hybrid_weight_budget_bytes()`. Under the switch the
  weight fill (`malloc_weight`, and the `Load::eval_gpu` gate in
  `primitives.cpp`) charges card weights so far plus the KV reserve against
  the device-local heap: tensors that fit take VRAM, the rest stay
  host-resident and the GPU still reads them. Without the switch the budget
  is unchanged (all weights device-local), asserted by a test case.
- **Accurate split accounting.** `VulkanAllocator` keeps
  `device_local_weight_memory_` next to `weight_memory_`; the activation/KV
  residency gate, `held_bytes`, and the discrete-eGPU fail-fast count the
  card-resident share only, so host-resident hybrid weights cannot strand
  the KV cache on the host. `mx.device_info()` reports the counter as
  `device_local_weight_memory`.
- **KV budget (the context cap).** New `serve/mlx_omarchy_serve/vram_kv.py`
  computes KV bytes per token (fp16 K/V; quantized bits+group with f32
  scale/bias per group) and the cap
  `(device_local_memory - device_local_weight_memory - reserve) // bytes`
  minus one 256-token growth block. `scripts/bench_decode.py` prints a
  `kv-budget:` line before generation and exits 4 when prompt + tokens +
  warmup would overrun the cap; `mlx-omarchy serve` clamps an over-budget
  `--context` to the same cap with a warning. Unknown inputs (no heap, an
  older wheel without the counter, an unreadable model config) skip the
  check loudly instead of guessing.
- Docs: `docs/ANY-GPU.md` (hybrid offload section), `docs/serve.md`,
  `docs/architecture.md`; `install.sh` ships `vram_kv.py`;
  `proofs/verify_pin.py` digests for `allocator.cpp` and `primitives.cpp`
  updated (accounting + load-gate budget only; no dispatch or barrier
  change).

## Commands and results (this session, rebased onto origin/main 5dac5a0de)

```
$ sh overlay/mlx/backend/omarchy/tests/run-weight-placement-tests.sh
weight-placement tests pass

$ python3 scripts/bench_decode.py --self-test
self-test: KV budget math pins the formulas and the cap
self-test: OK

$ pytest tests/test_vram_kv_budget.py tests/test_bench_decode.py \
    tests/test_serve_budget.py tests/test_install_sh_contract.py -q
137 passed, 1 xpassed, 58 subtests passed

$ python3 scripts/ci/omarchy_syntax_check.py .work/build --jobs 4
omarchy-syntax-check: 138/138 translation units pass

$ python3 proofs/verify_pin.py
13 source pins match
```

The syntax gate ran against the pinned MLX tree after
`scripts/prepare-mlx.sh`, CPU-only configure (`MLX_BUILD_OMARCHY=ON`,
`MLX_BUILD_TESTS=ON`). Local toolchain note: this box's `glslc` (shaderc
2023.2) segfaults on the i64 elementwise shaders and `glslangValidator`
12.0 lacks `GL_KHR_cooperative_matrix`, so the shader-header step had to
synthesize placeholder headers for the shaders those two tools cannot
compile; the C++ frontend sweep (136 TUs, including `allocator.cpp`,
`primitives.cpp`, `device_info.cpp`) is unaffected by that substitution.

## 6 GB card leg

The target card is a GTX 1660 (TU116, 6 GB, 256 MiB BAR1) on a homelab
node running kernel `7.0.14-32-pve`.

- Proprietary driver: NVIDIA userspace 550.163.01 is installed, but
  `nvidia-current` DKMS has no build for the running kernel, and no header
  package exists in apt for it (`pve-headers-7.0.14-32-pve` candidate:
  none). The version is not loaded.
- nouveau: `nouveau.ko` exists for the running kernel and the module loads
  with `modeset=0` but registers no PCI driver; `modeset=1` oopses during
  probe in `nvkm_gsp_fwsec_init` (NULL dereference, call trace through
  `nouveau_drm_probe`), leaving the modprobe in D state and the PCI device
  without a DRM driver.

With no kernel driver bound, there is no Vulkan device to run the model on.
Inference on a 6 GB card is NOT measured in this receipt. Clearing the
failed probe needs a reboot of that node, and the only kernel there with an
NVIDIA DKMS build is `6.14.11-9-pve` (not the running one), so the
hardware leg is left for a boot-window decision.

## Not verified here

- A FITQ 7B-13B model's actual split bytes, KV residency, and token output
  on the GTX 1660.
- The `serve` clamp and `bench_decode` preflight against a live discrete
  Vulkan device (covered by unit tests against stubbed device info only).
