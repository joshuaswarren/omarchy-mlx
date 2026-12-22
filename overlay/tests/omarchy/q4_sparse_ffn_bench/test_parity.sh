#!/usr/bin/env bash
# Bit-parity gate for the clean-room sparse Q4 FFN gather-GEMV against the
# dense gather_qmm_q4_w2 baseline. Every leg must report bit-identical
# (the sparse kernel may legally differ only on -0 vs +0, counted
# separately by the comparator).
set -euo pipefail
cd "$(dirname "$0")"
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
dense=../../../mlx/backend/omarchy/shaders/gather_qmm_q4_w2.comp
cc -O2 sparse_ffn_bench.c -lvulkan -o "$tmp/bench"
glslc -O --target-env=vulkan1.3 "$dense" -o "$tmp/dense.spv"
glslc -O --target-env=vulkan1.3 gather_q4_sparse_ffn.comp -o "$tmp/sparse.spv"
spirv-val --target-env vulkan1.3 "$tmp/dense.spv"
spirv-val --target-env vulkan1.3 "$tmp/sparse.spv"
# self-vs-self harness sanity
"$tmp/bench" 32 2048 2048 64 0 "$tmp/dense.spv" "$tmp/dense.spv"
# sparse vs dense across group sizes and activation sparsity levels
for gs in 32 64 128; do
  for sp in 0 50 90 100; do
    "$tmp/bench" 32 2048 2048 "$gs" "$sp" "$tmp/dense.spv" "$tmp/sparse.spv"
  done
done
# alternate shapes: small index_count, wide N, K=1024
"$tmp/bench" 8 1024 4096 64 75 "$tmp/dense.spv" "$tmp/sparse.spv"
"$tmp/bench" 128 2048 1024 64 60 "$tmp/dense.spv" "$tmp/sparse.spv"
