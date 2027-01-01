# 2027-01-01 — G29: RTX 5060 Ti Vulkan bring-up and two-eGPU pool leg (#3201)

## Root cause

On the 16-inch M1 Max eGPU host (kernel `7.3.0-6-2-egpu-ARCH`, NVIDIA open kernel module `620.73.04`, `nvidia-utils 620.73.04-1`), `/etc/environment` set:

```ini
__EGL_VENDOR_LIBRARY_FILENAMES=/usr/share/glvnd/egl_vendor.d/50_mesa.json
```

That global `pam_env` setting was added to keep the Wayland desktop compositor on the internal Apple GPU (Mesa EGL), but it leaked into every non-GUI shell, SSH session, and service.

During `vk_icdNegotiateLoaderICDInterfaceVersion` / `vkCreateInstance`, NVIDIA's aarch64 Vulkan ICD (`libGLX_nvidia.so.0` -> `libnvidia-glcore.so.620.73.04`) loads `libEGL.so.1` (GLVND) to initialize the desktop RM path via `/usr/share/glvnd/egl_vendor.d/10_nvidia.json` (`libEGL_nvidia.so.0`). When `__EGL_VENDOR_LIBRARY_FILENAMES` excludes `10_nvidia.json`, GLVND never loads `libEGL_nvidia.so.0`. The ICD then falls through to its Tegra fallback (`libnvrm_host1x.so`, `/dev/mods`, `libnvrm_gpu.so`, all `ENOENT`), never opens `/dev/nvidiactl`, returns `VK_ERROR_INITIALIZATION_FAILED` (`-3`), and returns `NULL` for `vkCreateInstance`.

Earlier probes misattributed this to a Tegra-only `620.73.04` build because tests of the older `615.78.08` tree sourced `vulkan-env.sh`, which overrode `__EGL_VENDOR_LIBRARY_FILENAMES` with `10_nvidia.json`, while `620.73.04` runs inherited `/etc/environment`'s Mesa-only pin. The `620.73.04` open module and userspace pair works without a kernel downgrade or reboot once `__EGL_VENDOR_LIBRARY_FILENAMES` is not pinned away from `10_nvidia.json`.

## Host fix

1. Moved `Environment=__EGL_VENDOR_LIBRARY_FILENAMES=/usr/share/glvnd/egl_vendor.d/50_mesa.json` out of `/etc/environment` and into `/etc/systemd/user/wayland-wm@hyprland.desktop.service.d/20-mesa-egl.conf`, preserving compositor EGL isolation without breaking non-GUI Vulkan enumeration.
2. Updated the `omarchy-egpu-pool` runner `.env` to list both external ICDs: `VK_DRIVER_FILES=/usr/share/vulkan/icd.d/intel_icd.json:/usr/share/vulkan/icd.d/nvidia_icd.json`.
3. Added `env -u __EGL_VENDOR_LIBRARY_FILENAMES` and `MLX_OMARCHY_FOREIGN_ICD: '1'` to `.github/workflows/egpu-pool.yml` (matching `egpu-slots.yml` and `egpu-pool-soak.yml`).

## Host receipt

- **Source commit:** `900b88bfb337203b06f405adef42ccb399f82edd`
- **Kernel:** `7.3.0-6-2-egpu-ARCH` (aarch64)
- **Wheel provenance:** `mlx-omarchy 0.34.0.dev202612302237+5e86bdb mx=0.34.0.dev202612302237+5e86bdb verified=match core.cpython-314-aarch64-linux-gnu.so=sha256:35309b964d781bcc libmlx.so=sha256:38a1d9d25ddcda87`
- **mlx-lm:** `0.31.3`
- **Model snapshot (`Qwen3-4B-Instruct-2507-4bit`, `qwen3`):**
  - `model_sha256`: `d428b00e57f6e8cc450df65ceb97d1d723a3a9a62e03bc443a030245a9e37577`
  - `quantization_sha256`: `72326bce7d5c0a3cccbda75df1a6fe32aa20b7ec423271b05a95a905472aa1d8`
  - `prompt_sha256`: `be8cdaaf4042cfbd26cd6c9164129eb76e527d1d3670104091cdb27b5a9da3c3`
- **Vulkan devices (default shell environment, no env overrides):**
  - `GPU0`: `Intel(R) Arc(tm) Pro B60 Graphics (BMG G21)` (`0x8086:0xe211`, PCI `0001:05:00.0`, `Intel open-source Mesa driver`, `Mesa 26.3.1-arch1.3`, firmware `GuC 70.72.1 HuC 8.2.10 DMC 2.6`)
  - `GPU1`: `NVIDIA GeForce RTX 5060 Ti` (`0x10de:0x2d04`, PCI `0001:09:00.0`, `NVIDIA`, `620.73.04`, VBIOS `98.06.4E.00.17`)
  - `GPU2`: `Apple M1 Max (G13C C0)` (`Borealis`, `Mesa 26.3.0-devel`)

### 1. `vulkaninfo --summary` (default shell environment)

Command (in a fresh shell after editing `/etc/environment`, with `__EGL_VENDOR_LIBRARY_FILENAMES` unset):

```bash
vulkaninfo --summary
```

Full output: [`vulkaninfo-summary.txt`](vulkaninfo-summary.txt). `GPU1` reports `NVIDIA GeForce RTX 5060 Ti`, `driverName = NVIDIA`, `driverInfo = 620.73.04`, `apiVersion = 1.4.357`.

### 2. `mlx-omarchy-info --list-devices --json`

Command:

```bash
MLX_OMARCHY_ALLOW_NON_APPLE=1 \
MLX_OMARCHY_FOREIGN_ICD=1 \
VK_DRIVER_FILES=/usr/share/vulkan/icd.d/intel_icd.json:/usr/share/vulkan/icd.d/nvidia_icd.json \
mlx-omarchy-info --list-devices --json
```

Full output: [`list-devices.json`](list-devices.json). Both external discrete GPUs report `vulkan_available: true` (`vulkan_index: 0` Intel Arc Pro B60 at `0001:05:00.0`; `vulkan_index: 1` NVIDIA GeForce RTX 5060 Ti at `0001:09:00.0`).

### 3. Short two-eGPU pool leg (`DevicePool`, width = 2)

Command: ran `serve/mlx_omarchy_serve/device_pool.py` (`DevicePool`) with `scripts/bench_egpu_pool.py` (`select_cards(..., count=2)`, `model_target`, `wave`, `verified_runtime`, `snapshot`) against the local `Qwen3-4B-Instruct-2507-4bit` snapshot (`HF_HUB_OFFLINE=1 MLX_OMARCHY_DEFER_TOKENS=0 MLX_DISABLE_COMPILE=1`, 1 warmup wave + 1 timed wave, 64 greedy tokens per card).

Full outputs: [`two-egpu-pool-leg.stdout`](two-egpu-pool-leg.stdout) and [`two-egpu-pool-leg.json`](two-egpu-pool-leg.json).

| Card | PCI Bus | Driver | Tokens | Greedy Digest | Vulkan Compute Dispatches | Reopen Check |
|---|---|---|---:|---|---:|---|
| Intel(R) Arc(tm) Pro B60 Graphics (BMG G21) | `0001:05:00.0` | Intel open-source Mesa driver (`Mesa 26.3.1-arch1.3`) | 64 | `fc6378f17ec6aade` | 39,249 | Pass (`64.0`) |
| NVIDIA GeForce RTX 5060 Ti | `0001:09:00.0` | NVIDIA (`620.73.04`) | 64 | `fc6378f17ec6aade` | 15,658 | Pass (`64.0`) |

- **Concurrent overlap:** `decode_windows_overlapped: true` (timed wave: RTX 5060 Ti `0.943s..3.100s`, Intel Arc Pro B60 `1.197s..6.649s`, wall `6.6567s`).
- **Numerical check:** exact 64-token greedy digest match (`fc6378f17ec6aade`) across both cards and both waves.
- **Dispatch check:** positive Vulkan compute dispatches on both cards; the harness samples only the
  Vulkan compute dispatch counter (libmlx trace snapshot), so no CPU dispatch count is recorded here.
- **Reopen check:** fresh-process pinned `mlx.core` fp16 `64x64` matmul round-trip verified on both devices (`device_name`, `pci_bus`, and result `64.0` exact).
- **Quiescence note:** this is a bring-up and functional pool-execution receipt, not a quiet-host throughput claim; co-tenant workloads were active on both cards during the 79 s leg and remained healthy afterward.

## Regression check

`scripts/bench_egpu_pool.py::select_cards()` names any missing pool card when an external discrete inventory row exposes no Vulkan device (`pool card <name> (<pci_bus>) exposes no Vulkan device; N distinct external Vulkan GPU(s) are required`), covered in `tests/test_bench_egpu_pool.py`:

- `test_pool_card_without_a_vulkan_device_is_named_in_the_failure`
- `test_two_egpu_pool_with_single_vulkan_device_names_missing_card`
- `test_default_width_names_every_missing_vulkan_pool_card`
- `test_forced_glvnd_vendor_is_refused`
