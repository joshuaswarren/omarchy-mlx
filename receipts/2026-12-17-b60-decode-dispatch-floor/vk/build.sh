#!/usr/bin/env bash
# Build and run the raw-Vulkan dispatch-floor harnesses against the Intel ICD.
# Needs: glslc, gcc, libvulkan (headers 1.3+). Run on a host exposing the Arc Pro B60.
set -euo pipefail
cd "$(dirname "$0")"
for s in trivial trivial8 trivial8b stream norm mm_unfused mm_fused mm_fused2; do
  glslc "$s.comp" -o "$s.spv"
done
gcc -O2 -o vkfloor vkfloor.c -lvulkan
gcc -O2 -o vkfloor2 vkfloor2.c -lvulkan
gcc -O2 -o vkfuse vkfuse.c -lvulkan
export VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/intel_icd.json
./vkfloor  .   # trivial + streaming kernels: no barrier / compute barrier / ALL_COMMANDS barrier
./vkfloor2 .   # which per-dispatch state change costs the dependent-dispatch penalty
./vkfuse   .   # norm -> matmul as two dispatches vs fused prologue variants
