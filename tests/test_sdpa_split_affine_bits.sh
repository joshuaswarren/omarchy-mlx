#!/usr/bin/env bash
# Compare all P1 float bits before the BF16 fold can hide a difference.
# Run on a subgroup-32 GPU with the pre-change .comp as the sole argument.
set -euo pipefail
base=${1:?pass the baseline sdpa_decode_split_q8_ms_p1.comp}
root=$(cd "$(dirname "$0")/.." && pwd)
shader=$root/overlay/mlx/backend/omarchy/shaders/sdpa_decode_split_q8_ms_p1.comp
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
"${CXX:-c++}" -O2 -std=c++20 "$root/tools/sealkv_value_abba.cpp" -lvulkan -o "$tmp/probe"
sha256sum "$base" "$shader"

check() {
    local bits=$1 dim=$2 r=$3
    local flags=(-O --target-env=vulkan1.3 -DSPLIT_BITS="$bits" -DHEAD_DIM="$dim" -DSPLIT_R="$r" "${@:4}")
    glslc "${flags[@]}" "$base" -o "$tmp/a.spv"
    glslc "${flags[@]}" "$shader" -o "$tmp/b.spv"
    sha256sum "$tmp/"*.spv
    if cmp -s "$tmp/a.spv" "$tmp/b.spv"; then
        echo 'identical SPIR-V: not an A/B test' >&2
        exit 1
    fi
    local pair=("$tmp/probe" "$tmp/a.spv" "$tmp/b.spv" "$bits" "$bits" "$dim" "$r")
    "${pair[@]}" 1025 0 1 0 64 affine 0
    "${pair[@]}" 257 0 3 1 64 affine 0
    "${pair[@]}" 131 0 2 2 32 affine 0
    # Stage64 only defines max and sum for an entirely masked tile.
    if (( $# == 3 )); then
        "${pair[@]}" 128 0 1 3 64 affine 0
    fi
}

for bits in 4 8; do
    for r in 1 2 3 4 8; do
        check "$bits" 128 "$r"
        if (( r != 3 )); then check "$bits" 256 "$r"; fi
    done
done
check 8 256 8 -DSTAGE_K64=1
