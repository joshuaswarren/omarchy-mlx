#!/usr/bin/env bash
# Shipped, load-ahead and weight-ahead 128-row prefill tiles.
#   bash screen.sh build                         CPU only: SPIR-V arms and the benchmark, into $OUT
#   DEVICE="Apple M2 Max" bash screen.sh run     two passes; hold the GPU lock
set -euo pipefail
cd "$(dirname "$0")"
OUT=${OUT:-/tmp/qmm-prefill-screen}
S=../../overlay/mlx/backend/omarchy/shaders/qmm_coopmat.comp
BENCH=../2026-12-24-g13-qmm-load-ahead/tile_bench.cpp
FLAGS="-DX_F32=1 -DOUT_BF16=1 -DFULL_N=1 -DRASTER_GM=4 -DLDS_PAD=1 -DTILE_ROWS=128 -DSG8=1 -DSTEP_K_VAL=64 -DCOALESCED_W=1 -DFULL_M=1"
case "${1:-}" in
  build)
    mkdir -p "$OUT"
    for tile in fm fms; do
      shift_m=""; [ $tile = fms ] && shift_m="-DSHIFT_M=1"
      for arm in shipped: ahead:-DA_AHEAD=1 "wahead:-DA_AHEAD=1 -DW_AHEAD=1"; do
        out=$OUT/${tile}_${arm%%:*}.spv
        glslc -O --target-env=vulkan1.3 $FLAGS $shift_m ${arm#*:} "$S" -o "$out"
        spirv-val --target-env vulkan1.3 "$out"
      done
    done
    [ -n "${SKIP_BENCH:-}" ] || g++ -std=c++20 -O2 "$BENCH" -lvulkan -o "$OUT/tile_bench"
    sha256sum "$OUT"/*.spv
    ;;
  run)
    for pass in 1 2; do
      echo "== pass $pass"
      # M N K: gate/up and down projection shapes, then short and ragged prompts.
      for spec in "fm 2048 12288 4096" "fm 2048 4096 12288" "fm 512 12288 4096" "fms 2000 12288 4096" "fms 511 12288 4096"; do
        read -r tile m n k <<<"$spec"
        timeout 120 "$OUT/tile_bench" "$m" "$n" "$k" "${ROUNDS:-8}" "$DEVICE" \
          "$OUT/${tile}_shipped.spv:128:32:4" "$OUT/${tile}_ahead.spv:128:32:4" "$OUT/${tile}_wahead.spv:128:32:4"
      done
    done
    ;;
  *) sed -n '2,4p' "$0"; exit 2 ;;
esac
