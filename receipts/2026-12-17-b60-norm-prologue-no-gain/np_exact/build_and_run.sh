#!/usr/bin/env bash
# Bit-exactness check of the norm-prologue Q4 word GEMV on a Vulkan device.
# Compares, element by element over random rows (magnitudes 1e-3..3000 with
# outliers, the unit-offset weight flag, three eps values):
#   (1) the prologue's normalised row == the standalone scalar fast_norm output
#   (2) the prologue GEMV output == base R2S16 GEMV reading the standalone norm
# NP_NEG=1 perturbs eps in the prologue arm only (negative control: must FAIL).
# NP_GRID=<n> launches n persistent workgroups instead of one per column group.
#
# Usage: SHADER_DIR=<overlay/mlx/backend/omarchy/shaders of the patched tree> \
#        build_and_run.sh [trials]
# Needs glslc, gcc, libvulkan; run where the GPU is (or build elsewhere and copy
# the spv files plus the vkexact binary).
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
sh="${SHADER_DIR:?set SHADER_DIR to the patched shaders directory}"
out="${NP_EXACT_OUT:-$(mktemp -d)}"
G="${GLSLC:-glslc}"
B="-DUSE_BF16=1 -DUSE_SUBGROUP=1 -DQMM_VEC_Q4_WORD=1 -DROWS_PER_SLOT=2 -DSLOTS_PER_GROUP=16"
# shellcheck disable=SC2086  # $B is a deliberate flag list
"$G" -O --target-env=vulkan1.3 -DUSE_BF16=1 "$sh/fast_norm.comp" -o "$out/fast_rms_norm_bf16.spv"
"$G" -O --target-env=vulkan1.3 $B "$sh/qmm_vec.comp" -o "$out/r2s16_base.spv"
"$G" -O --target-env=vulkan1.3 $B -DQMM_NORM_PROLOGUE=1 "$sh/qmm_vec.comp" -o "$out/r2s16_np.spv"
"$G" -O --target-env=vulkan1.3 $B -DQMM_NORM_PROLOGUE=1 -DQMM_NP_DUMP=1 "$sh/qmm_vec.comp" -o "$out/r2s16_np_dump.spv"
gcc -O2 -o "$out/vkexact" "$here/vkexact.c" -lvulkan
export VK_ICD_FILENAMES="${VK_ICD_FILENAMES:-/usr/share/vulkan/icd.d/intel_icd.json}"
"$out/vkexact" "$out" "${1:-60}"
