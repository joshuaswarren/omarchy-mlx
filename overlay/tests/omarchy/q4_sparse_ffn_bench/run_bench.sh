#!/usr/bin/env bash
# ABBA timing driver: dense gather_qmm_q4_w2 vs sparse gather_q4_sparse_ffn
# across activation-sparsity levels. Run on a quiet Apple-M Linux host with
# glslc, spirv-val and cc -lvulkan; run from this directory (the dense shader
# is read from the repo tree).
set -euo pipefail
cd "$(dirname "$0")"
W="$(mktemp -d "${TMPDIR:-/tmp}/q4-sparse-ffn.XXXXXX")"
echo "workdir: $W"
export VK_ICD_FILENAMES="${VK_ICD_FILENAMES:-/usr/share/vulkan/icd.d/aurora_icd.aarch64.json}"
echo "kernel: $(uname -r)"
echo "mesa: $(pacman -Q vulkan-aurora 2>/dev/null || true)"
echo "battery-temp: $(cat /sys/class/power_supply/macsmc-battery/temp 2>/dev/null || echo n/a)"
sha256sum ../../../mlx/backend/omarchy/shaders/gather_qmm_q4_w2.comp gather_q4_sparse_ffn.comp sparse_ffn_bench.c
glslc -O --target-env=vulkan1.3 ../../../mlx/backend/omarchy/shaders/gather_qmm_q4_w2.comp -o "$W/dense.spv"
glslc -O --target-env=vulkan1.3 gather_q4_sparse_ffn.comp -o "$W/sparse.spv"
spirv-val --target-env vulkan1.3 "$W/dense.spv"
spirv-val --target-env vulkan1.3 "$W/sparse.spv"
echo "== spv sha256 =="
sha256sum "$W"/*.spv
cc -O2 sparse_ffn_bench.c -lvulkan -o "$W/bench"
echo "== driver-compiled stats (shaderdb) =="
MESA_SHADER_CACHE_DISABLE=true AGX_MESA_DEBUG=shaderdb "$W/bench" 32 2048 2048 64 0 "$W/dense.spv" "$W/sparse.spv" 2>&1 | grep -Ei "CS shader|instr|gpr|mismatch|identical|device" || true
echo "== parity + timing (AB/BA arg order, 6 blocks) =="
for gs in 64 32 128; do
  for sp in 0 50 90; do
    echo "-- ic=32 K=2048 N=2048 gs=$gs sparsity=$sp%"
    for i in 1 2 3 4 5 6; do
      "$W/bench" 32 2048 2048 "$gs" "$sp" "$W/dense.spv" "$W/sparse.spv" | tail -3
      "$W/bench" 32 2048 2048 "$gs" "$sp" "$W/sparse.spv" "$W/dense.spv" | tail -3
    done
  done
done
echo "== edge: 100% sparse, and a wide-N / tall-IC shape =="
"$W/bench" 32 2048 2048 64 100 "$W/dense.spv" "$W/sparse.spv"
"$W/bench" 128 1024 4096 64 60 "$W/dense.spv" "$W/sparse.spv"
echo "battery-temp-after: $(cat /sys/class/power_supply/macsmc-battery/temp 2>/dev/null || echo n/a)"
echo "DONE"
