#!/bin/bash
# BEY-05 r6: arena headroom probe under the packaged Honeykrisp ICD.
set -u
D=$HOME/scratch/w7w-bey05-r4
export VK_ICD_FILENAMES=/usr/lib/omarchy-mlx/vulkan/honeykrisp_icd.aarch64.json
cd "$D" || exit 1
cc -O2 -o arena_headroom arena_headroom.c -lvulkan || exit 1
flock -x /tmp/gpu.lock "$D/arena_headroom" | tee "$D/headroom-r6.log"
echo "HEADROOM-R6-DONE"
