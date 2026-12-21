#!/bin/sh
# Compare the production scan to the in-order reference on the same Vulkan device.
set -eu
cd "$(dirname "$0")"
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
shader=../../../mlx/backend/omarchy/shaders/gated_delta_prefill.comp
cc -O2 gdn_prefill_bench.c -lvulkan -o "$tmp/bench"
glslc -O --target-env=vulkan1.3 -DLEGACY_PRODUCTS=1 "$shader" -o "$tmp/ref.spv"
glslc -O --target-env=vulkan1.3 "$shader" -o "$tmp/scan.spv"
for t in 2 4 32 63; do
  GDN_C=$t "$tmp/bench" "$t" 32 4 "$tmp/ref.spv" "$tmp/scan.spv"
done
# Include masked, per-key decay and a partial tail after two snapshots.
GDN_C=64 "$tmp/bench" 129 32 7 "$tmp/ref.spv" "$tmp/scan.spv"
