#!/usr/bin/env bash
# Bit-identity and timing of the large-tile Intel qmm builds against QmmPrefillCoopmat16XeBF16 (the route ragged
# row counts used to take), on the Arc Pro B60, over the tail-chunk shapes of a Qwen3.8-9B-4Bit prefill plus
# larger ragged row counts.
#
# Required environment: SHADER_DIR (overlay/mlx/backend/omarchy/shaders), BENCH_SRC
#   (overlay/tests/omarchy/qmm_tile_bench/qmm_tile_bench.c). Needs glslc, gcc, libvulkan with the bfloat16 headers.
# Optional: WORK (default ./qmm-ragged-work), LOCK (default /tmp/b60-gpu.lock), GLSLC (default glslc).
# Candidates: S16 = qmm_intel_bf16_big.comp at SG_M=1 SG_N=4 BPS=2 NB=1 (16x64 tile, 128 lanes), then the
# 128x128 and 256x128 builds. Each row prints time and bit-identical / MISMATCH against the baseline.
set -eu
: "${SHADER_DIR:?}" "${BENCH_SRC:?}"
G="${GLSLC:-glslc}"
WORK="${WORK:-./qmm-ragged-work}"
mkdir -p "$WORK"
FLAGS="-O --target-env=vulkan1.3"
# shellcheck disable=SC2086
$G $FLAGS "$SHADER_DIR/qmm_coopmat16_xe.comp" -o "$WORK/xe.spv"
# shellcheck disable=SC2086
$G $FLAGS -DSG_M=1 -DSG_N=4 -DBPS=2 -DNB=1 "$SHADER_DIR/qmm_intel_bf16_big.comp" -o "$WORK/s16.spv"
# shellcheck disable=SC2086
$G $FLAGS -DSG_M=4 -DSG_N=4 -DBPS=4 -DNB=2 "$SHADER_DIR/qmm_intel_bf16_big.comp" -o "$WORK/t128.spv"
# shellcheck disable=SC2086
$G $FLAGS -DSG_M=8 -DSG_N=4 -DBPS=4 -DNB=2 "$SHADER_DIR/qmm_intel_bf16_big.comp" -o "$WORK/t256.spv"
gcc -O2 -o "$WORK/qmm_tile_bench" "$BENCH_SRC" -lvulkan
export VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/intel_icd.json
bench() {  # $1 = "M N K"
  echo "== $1"
  # shellcheck disable=SC2086
  flock -x "${LOCK:-/tmp/b60-gpu.lock}" "$WORK/qmm_tile_bench" $1 \
    "$WORK/xe.spv" 16 32 "$WORK/s16.spv" 16 64 "$WORK/t128.spv" 128 128 "$WORK/t256.spv" 256 128 | tail -4
}
# the 15-row tail pass: attention/GDN projections (N 4096, 8192, 12288, 6144), down projection (K 12288), narrow gates
bench "15 4096 4096"
bench "15 8192 4096"
bench "15 12288 4096"
bench "15 4096 12288"
bench "15 32 4096"
bench "15 1024 4096"
# other ragged row counts
bench "7 4096 4096"
bench "31 12288 4096"
bench "47 4096 4096"
bench "100 4096 4096"
bench "1023 4096 4096"
