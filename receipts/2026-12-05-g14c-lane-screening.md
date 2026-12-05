# G14C (M2 Max) lane screening: two merged lanes regress when env-forced

Date: 2026-12-05. Host: jw14m2-linux (Apple M2 Max, `Apple M2 Max (G14C B1)`,
96 GB unified memory, Borealis Vulkan).

- source commit: omarchy-mlx `3ad7366b5` (the wheel below was built from it)
- wheel: `mlx_omarchy-0.32.4.dev202612042245+3ad7366b5-cp314-cp314-linux_aarch64.whl`
- kernel: `Linux jw14m2-linux 7.3.0-1-41-ARCH` (aarch64); Mesa: Borealis,
  mesa-git `1650fc1a33` (`/usr/lib/omarchy-mlx/vulkan/mesa-git-sha`)
- Vulkan device: `Apple M2 Max (G14C B1)`; driver `Borealis` (vulkaninfo with a
  file_format_version-fixed ICD copy; the packaged ICD json is missing the
  `file_format_version` field and is skipped by the loader, see the doc note)
- model and quantization: `Qwen4-35B-A3B-oQ4e-mtp` (oQ4e 4-bit/group-64 affine,
  group-32 4-bit PLE n-gram tables with bf16 scales/biases), resident tables
  byte-verified against the checkpoint shards
- exact command: `MLX_OMARCHY_<FLAG>=1 python wAQ-r28-census-jwm2.py` — 16
  greedy tokens, prompt fixed in the script, one run per arm, sequential on
  the same host, nothing else on the GPU (checked
  `/sys/class/drm/renderD128/device/gpu_memory` user_committed before/after)
- numerical result: greedy ids identical across all five arms
  `[314, 9338, 11690, 303, 58252, 477, 13, 561, 17435, ...]`
- dispatch trace: not captured for this screen (the diagnostics wheel was
  unavailable); the timing medians are in the table
- timing and thermal procedure: median of 16 tokens from the census script's
  own timer, one arm at a time with a cool-down gap, host idle, no browser
  or desktop GPU clients (the standing lab rule), no reboots in between
- no reboot, bring-up or recovery was performed; the device stayed open

| Arm | tok/s | vs base |
|---|---:|---:|
| base (no overrides) | 23.43 | — |
| `MLX_OMARCHY_ADD_NORM_BF16_VEC4=1` | 23.23 | -0.9% |
| `MLX_OMARCHY_GDN_RECUR8_R2=1` | 11.76 | **-49.8%** |
| `MLX_OMARCHY_LM_R2S16=1` | 12.03 | **-48.6%** |
| `MLX_OMARCHY_QMM_PAD_ROWS=1` | 23.39 | -0.2% |

Both part-level defaults already key on the right parts (`GDN_RECUR8_R2`
defaults on G16S only; `LM_R2S16` defaults on G13C only), so nothing ships
wrong today. The risk is the env overrides: forcing either flag on a
M2 Max halves throughput. The kernel-flags entries now carry the warning
from this receipt.
