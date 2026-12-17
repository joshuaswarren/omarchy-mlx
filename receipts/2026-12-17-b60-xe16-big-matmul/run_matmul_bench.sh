#!/usr/bin/env bash
# Bit-identity and timing of the 128x128 / 256x128 Xe16 dense bf16 matmul tiles against the 32x32 build,
# on the Arc Pro B60, over the attention shapes the Qwen3.8 prefill dispatches plus tail, alpha, small and
# persistent-loop cases.
#
# Required environment: SHADER_DIR (overlay/mlx/backend/omarchy/shaders), BENCH_SRC
#   (overlay/tests/omarchy/matmul_tile_bench/matmul_tile_bench.c). Needs glslc, gcc, libvulkan.
# Optional: WORK (default ./mm-bench-work), LOCK (default /tmp/b60-gpu.lock), GLSLC (default glslc).
# Each line: "M N K batch flags" (flags bit0 = rhs column-major), optional MB_ALPHA / MB_GRID_DIV.
set -eu
: "${SHADER_DIR:?}" "${BENCH_SRC:?}"
G="${GLSLC:-glslc}"
WORK="${WORK:-./mm-bench-work}"
mkdir -p "$WORK"
FLAGS="-O --target-env=vulkan1.3"
# shellcheck disable=SC2086
$G $FLAGS "$SHADER_DIR/matmul_coopmat_xe16.comp" -o "$WORK/base.spv"
# shellcheck disable=SC2086
$G $FLAGS -DSG_M_N=4 "$SHADER_DIR/matmul_coopmat_xe16_big.comp" -o "$WORK/t128.spv"
# shellcheck disable=SC2086
$G $FLAGS -DSG_M_N=8 "$SHADER_DIR/matmul_coopmat_xe16_big.comp" -o "$WORK/t256.spv"
gcc -O2 -o "$WORK/matmul_tile_bench" "$BENCH_SRC" -lvulkan
export VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/intel_icd.json
bench() {  # $1 = "M N K batch flags"
  echo "== $1 ${MB_ALPHA:+alpha=$MB_ALPHA}${MB_GRID_DIV:+ grid_div=$MB_GRID_DIV}"
  # shellcheck disable=SC2086
  flock -x "${LOCK:-/tmp/b60-gpu.lock}" "$WORK/matmul_tile_bench" $1 \
    "$WORK/base.spv" 32 32 "$WORK/t128.spv" 128 128 "$WORK/t256.spv" 256 128 | tail -3
}
# attention shapes of the 2048-token prefill (chunk 1024 then the 1008-row chunk; 16 batch = 4 x 4 heads)
MB_ALPHA=0.0625 bench "1024 1024 256 16 1"
MB_ALPHA=0.0625 bench "1008 2032 256 16 1"
bench "1024 256 1024 16 0"
bench "1008 256 2032 16 0"
# M / N / K tails, both rhs orientations, alpha
MB_ALPHA=0.0625 bench "1000 2056 1008 4 1"
bench "1000 264 1040 4 0"
bench "130 136 48 3 1"
bench "130 136 48 3 0"
# persistent-loop path (each workgroup loops over several tiles)
MB_GRID_DIV=2 MB_ALPHA=0.0625 bench "1000 2056 1008 4 1"
MB_GRID_DIV=2 bench "1000 264 1040 4 0"
