#!/usr/bin/env bash
# CPU only: build the SPIR-V arms, the broken control and the benchmark. Run in a directory that holds
# tile_bench.cpp and qmm_coopmat.comp with screen_arms.diff applied (it adds the SwiGLU loops that lost).
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p spv
S=qmm_coopmat.comp
# Wrong on purpose: the layout check expects the wrong neighbour, so every output must turn into NaN.
sed 's/uint(cells\[1\]) == cell + 1u/uint(cells[1]) == cell + 2u/' $S > broken_check.comp
[ "$(diff $S broken_check.comp | grep -c '^>')" = 2 ] || { echo "control edit did not apply twice" >&2; exit 1; }
COMMON="-DX_F32=1 -DOUT_BF16=1 -DFULL_N=1 -DLDS_PAD=1 -DSTEP_K_VAL=64 -DCOALESCED_W=1 -DFULL_M=1"
T128="$COMMON -DTILE_ROWS=128 -DSG8=1"
T64="$COMMON -DTILE_ROWS=64 -DSG4=1"
b() {
  local out=$1 src=$2
  shift 2
  glslc -O --target-env=vulkan1.3 "$@" "$src" -o "spv/$out.spv"
  spirv-val --target-env vulkan1.3 "spv/$out.spv"
}
for m in fm fms; do
  X=""; [ $m = fms ] && X="-DSHIFT_M=1"
  b t128_$m $S $T128 $X -DRASTER_GM=4
  b t128_${m}_ahead $S $T128 $X -DRASTER_GM=4 -DA_AHEAD=1
  b n1_$m $S $T128 $X -DRASTER_GM=1
  b n1_${m}_ahead $S $T128 $X -DRASTER_GM=1 -DA_AHEAD=1
  b t64_$m $S $T64 $X -DRASTER_GM=4
  b t64_${m}_ahead $S $T64 $X -DRASTER_GM=4 -DA_AHEAD=1
  b sw_$m $S $T128 $X -DRASTER_GM=4 -DFUSED_SWIGLU=1
  b sw_${m}_v1 $S $T128 $X -DRASTER_GM=4 -DFUSED_SWIGLU=1 -DA_AHEAD=1
  b sw_${m}_v2 $S $T128 $X -DRASTER_GM=4 -DFUSED_SWIGLU=1 -DA_AHEAD=2
  b sw_${m}_v3 $S $T128 $X -DRASTER_GM=4 -DFUSED_SWIGLU=1 -DA_AHEAD=3
  b n1_${m}_broken broken_check.comp $T128 $X -DRASTER_GM=1 -DA_AHEAD=1
  b sw_${m}_broken broken_check.comp $T128 $X -DRASTER_GM=4 -DFUSED_SWIGLU=1 -DA_AHEAD=1
done
g++ -std=c++20 -O2 tile_bench.cpp -lvulkan -o tile_bench
sha256sum spv/*.spv tile_bench tile_bench.cpp qmm_coopmat.comp
