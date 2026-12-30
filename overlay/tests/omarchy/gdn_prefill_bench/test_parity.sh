#!/usr/bin/env bash
# Compare the production scan to the in-order reference on the same Vulkan device.
set -euo pipefail
unset GDN_CAP_DIR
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
# Both decay dtypes, scalar/per-key, masked/unmasked, and a tail after two snapshots.
for flags in 0 1 2 3 4 5 6 7; do
  GDN_C=64 "$tmp/bench" 129 32 "$flags" "$tmp/ref.spv" "$tmp/scan.spv"
done
