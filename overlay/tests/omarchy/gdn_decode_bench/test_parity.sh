#!/usr/bin/env bash
# Compare the production tiled decode kernel to itself (compiled from stock
# and patched sources) on the same Vulkan device: bit-for-bit y + state-out.
set -euo pipefail
cd "$(dirname "$0")"
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
shader=../../../mlx/backend/omarchy/shaders/gated_delta_decode.comp
cc -O2 gdn_decode_bench.c -lvulkan -o "$tmp/bench"
glslc -O --target-env=vulkan1.3 -DQKV_BF16=1 "$shader" -o "$tmp/dec.spv"
for flags in 0 8; do
  "$tmp/bench" 16 16 "$flags" "$tmp/dec.spv" "$tmp/dec.spv"
  "$tmp/bench" 64 16 "$flags" "$tmp/dec.spv" "$tmp/dec.spv"
done
