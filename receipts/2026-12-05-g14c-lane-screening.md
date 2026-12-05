# G14C (M2 Max) lane screening: two merged lanes regress when env-forced

Date: 2026-12-05. Host: a lab M2 Max (G14C B1, 96 GB unified memory,
Borealis Vulkan); the hostname is withheld from the public receipt, and the
full unredacted receipt lives in the lane's private state.

- source commit: omarchy-mlx `3ad7366b5` (the wheel below was built from it)
- wheel: `mlx_omarchy-0.32.4.dev202612042245+3ad7366b5-cp314-cp314-linux_aarch64.whl`,
  loaded for every run from the census venv's site-packages (verified
  `mlx.core.__file__` under the venv before each arm; no system fallback)
- kernel: `Linux ... 7.3.0-1-41-ARCH` (aarch64); Mesa: Borealis,
  mesa-git `1650fc1a33` (`/usr/lib/omarchy-mlx/vulkan/mesa-git-sha`)
- Vulkan device: `Apple M2 Max (G14C B1)`; driver `Borealis`
- model and quantization: `Qwen4-35B-A3B-oQ4e-mtp` (oQ4e 4-bit/group-64 affine,
  group-32 4-bit PLE n-gram tables with bf16 scales/biases), resident tables
  byte-verified against the checkpoint shards
- exact command: `MLX_OMARCHY_<FLAG>=1 python wAQ-r28-census-jwm2.py` — 16
  greedy tokens, prompt fixed in the script, one run per arm, sequential on
  the same host, nothing else on the GPU (checked
  `<render-node>/device/gpu_memory` user_committed before/after)
- numerical result: greedy ids identical across all five arms
  `[314, 9338, 11690, 303, 58252, 477, 13, 561, 17435, ...]`
- dispatch trace: NOT captured for this screen (the diagnostics wheel was
  unavailable). The -49.8%/-48.6% numbers are scoped to the verified A/B
  runtime wall-clock comparison only; no dispatch-level mechanism is claimed.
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
