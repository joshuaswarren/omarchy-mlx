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
      for arm in shipped: ahead:-DA_AHEAD=1 "early:-DEARLY_LOADS=1"; do
        out=$OUT/${tile}_${arm%%:*}.spv
        glslc -O --target-env=vulkan1.3 $FLAGS $shift_m ${arm#*:} "$S" -o "$out"
        spirv-val --target-env vulkan1.3 "$out"
      done
    done
    [ -n "${SKIP_BENCH:-}" ] || g++ -std=c++20 -O2 "$BENCH" -lvulkan -o "$OUT/tile_bench"
    sha256sum "$OUT"/*.spv
    ;;
  run)
    rc=0
    for pass in 1 2; do
      echo "== pass $pass"
      # M N K: gate/up and down projection shapes, then short and ragged prompts.
      for spec in "fm 2048 12288 4096" "fm 2048 4096 12288" "fm 512 12288 4096" "fms 2000 12288 4096" "fms 511 12288 4096"; do
        read -r tile m n k <<<"$spec"
        out=$(timeout 120 "$OUT/tile_bench" "$m" "$n" "$k" "${ROUNDS:-8}" "$DEVICE" \
          "$OUT/${tile}_shipped.spv:128:32:4" "$OUT/${tile}_ahead.spv:128:32:4" "$OUT/${tile}_early.spv:128:32:4") || rc=1
        printf '%s\n' "$out"
        printf '%s\n' "$out" | awk -v tile="$tile" '
          function med(line, s) {
            s = line
            if (sub(/.*med=[[:space:]]*/, "", s) == 0) return 0
            sub(/[^0-9.].*/, "", s)
            return s + 0
          }
          $1 ~ ("(^|/)" tile "_ahead\\.spv$") { ahead = med($0) }
          $1 ~ ("(^|/)" tile "_early\\.spv$") { early = med($0) }
          END {
            if (ahead <= 0 || early <= 0) { printf "  FAIL missing median for %s\n", tile; exit 1 }
            pct = 100.0 * (ahead / early - 1.0)
            ok = (pct >= 2.0)
            printf "  early vs ahead: %+.2f%% (%s, bar >= +2.00%%)\n", pct, ok ? "PASS" : "FAIL"
            exit ok ? 0 : 1
          }' || rc=1
      done
    done
    exit "$rc"
    ;;
  *) sed -n '2,4p' "$0"; exit 2 ;;
esac
