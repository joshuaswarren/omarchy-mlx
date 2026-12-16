#!/bin/bash
# BEY-05 r5: LD_PRELOAD census of GEM_BIND_OBJECT calls during
# Qwen3-4B-4bit model load + warmup decode. Unlike strace, this shows the
# bind struct contents (op/flags/handle/range) — the failing bind's size
# vs the neighbors is the open question after the r4 census showed only
# ~17 bind ioctls with successes immediately after the ENOSPC.
set -u
D=$HOME/scratch/w7w-bey05-r4
export PATH="$HOME/.venvs/w7w-bey05/bin:$PATH"
export MLX_OMARCHY_NO_MLXLM_WARNING=1 HF_HUB_OFFLINE=1
export VK_ICD_FILENAMES=/usr/lib/omarchy-mlx/vulkan/honeykrisp_icd.aarch64.json
DRV=$HOME/src/omarchy-mlx-w7w/tools/profile_decode_driver.py
cd "$D" || exit 1
cc -O2 -shared -fPIC -o "$D/tsbind_shim.so" "$D/tsbind_shim.c" -ldl || exit 1
flock -x /tmp/gpu.lock bash -c "
  export MLX_OMARCHY_GPU_PROFILE=$D/prof-shim.ndjson MLX_OMARCHY_GPU_PROFILE_LABEL=shim-census
  export LD_PRELOAD=$D/tsbind_shim.so TSBIND_LOG=$D/binds.log
  python3 $DRV --model mlx-community/Qwen3-4B-4bit --prompt-tokens 64 --warmup-tokens 8 --tokens 8 --out $D/win-shim.jsonl \
    > $D/decode-shim.log 2>&1
"
echo "SHIM-CENSUS-DONE"
grep -an 'BIND' "$D/binds.log" | head -60
grep -nE 'vkCreateQueryPool|ENOSPC|attach' "$D/decode-shim.log" | head -10
