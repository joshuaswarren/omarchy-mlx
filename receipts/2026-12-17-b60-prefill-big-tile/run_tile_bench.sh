#!/usr/bin/env bash
# Bit-identity and timing of the large Intel bf16 qmm prefill tiles against the 32x32 build,
# on the Arc Pro B60, over one shape.
#
# usage: run_tile_bench.sh M N K
# Required environment: SHADER_DIR (overlay/mlx/backend/omarchy/shaders), BENCH_SRC
#   (overlay/tests/omarchy/qmm_tile_bench/qmm_tile_bench.c). Needs glslc, gcc, libvulkan.
# Optional: QB_GRID_DIV=<d> shrinks the candidates' grid by d in x and 2 in y so every
#   workgroup loops over several tiles (the persistent-loop path); LOCK (default /tmp/b60-gpu.lock).
# The ICD is pinned by exact path; the bench prints the device name and its shared-memory limit.
set -eu
: "${SHADER_DIR:?}" "${BENCH_SRC:?}"
G="${GLSLC:-glslc}"
out="$(mktemp -d)"
FLAGS="-O --target-env=vulkan1.3"
# shellcheck disable=SC2086
$G $FLAGS -DTILE_M=32 "$SHADER_DIR/qmm_intel_bf16.comp" -o "$out/base.spv"
# shellcheck disable=SC2086
$G $FLAGS -DSG_M=8 -DSG_N=4 -DBPS=4 -DNB=2 "$SHADER_DIR/qmm_intel_bf16_big.comp" -o "$out/t256.spv"
# shellcheck disable=SC2086
$G $FLAGS -DSG_M=4 -DSG_N=4 -DBPS=4 -DNB=2 "$SHADER_DIR/qmm_intel_bf16_big.comp" -o "$out/t128.spv"
gcc -O2 -o "$out/qmm_tile_bench" "$BENCH_SRC" -lvulkan
export VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/intel_icd.json
flock -x "${LOCK:-/tmp/b60-gpu.lock}" "$out/qmm_tile_bench" "$1" "$2" "$3" \
  "$out/base.spv" 32 32 "$out/t128.spv" 128 128 "$out/t256.spv" 256 128
