#!/usr/bin/env bash
# Driver statistics per arm. ROUNDS 0: pipelines are compiled, nothing is submitted to the GPU.
set -uo pipefail
cd "$(dirname "$0")"
export VK_ICD_FILENAMES=${VK_ICD_FILENAMES:-/usr/share/vulkan/icd.d/aurora_icd.aarch64.json}
export MESA_SHADER_CACHE_DISABLE=true AGX_MESA_DEBUG=shaderdb
for a in t128_fm t128_fm_ahead t128_fms t128_fms_ahead n1_fm n1_fm_ahead n1_fms n1_fms_ahead \
         sw_fm sw_fm_v1 sw_fm_v2 sw_fm_v3 sw_fms sw_fms_v1 sw_fms_v2 sw_fms_v3 t64_fm t64_fm_ahead t64_fms t64_fms_ahead; do
  printf '%-16s ' "$a"
  timeout 60 ./tile_bench 128 64 64 0 "${DEVICE:-Apple M1}" "spv/$a.spv:128:32:4" 2>&1 | grep -iE 'instr|error|fail|no device' | head -1 | cut -c1-260
done
