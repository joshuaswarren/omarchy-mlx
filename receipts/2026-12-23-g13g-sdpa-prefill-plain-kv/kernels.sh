#!/usr/bin/env bash
# The four PLAIN_KV twins against the kernels they replace: output bits and interleaved kernel times.
# Needs glslc, g++, the Vulkan loader and an Apple GPU. No MLX build, no model. Run it while holding the GPU lock.
#   bash kernels.sh
#   ROUNDS=0 bash kernels.sh   compiles everything and creates the pipelines, but submits no GPU work
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
shader=$here/../../overlay/mlx/backend/omarchy/shaders/sdpa_prefill_flash_causal_coopmat.comp
rounds=${ROUNDS:-8}
work=$(mktemp -d)
cd "$work"
g++ -std=c++20 -O2 "$here/sdpa_bench.cpp" -lvulkan -o sdpa_bench
for name in shared: tail:-DTAIL_K=1 rs:-DREGSM=1 rs_tail:"-DREGSM=1 -DTAIL_K=1"; do
  glslc -O --target-env=vulkan1.3 -DQ_CHUNK=8 ${name#*:} "$shader" -o "${name%%:*}.spv"
  glslc -O --target-env=vulkan1.3 -DQ_CHUNK=8 ${name#*:} -DPLAIN_KV=1 "$shader" -o "${name%%:*}_plain.spv"
done
# Two controls that must differ: a wrong layout check and a wrong key.
sed 's/coopMatLoad(cells, s_s, probe, MAT, gl_CooperativeMatrixLayoutRowMajor)/coopMatLoad(cells, s_s, probe, MAT, gl_CooperativeMatrixLayoutColumnMajor)/' "$shader" > layout.comp
sed 's/km\[1\] = k\[ki + k_next\]/km[1] = k[ki]/' "$shader" > key.comp
for m in layout key; do glslc -O --target-env=vulkan1.3 -DQ_CHUNK=8 -DPLAIN_KV=1 "$m.comp" -o "broken_$m.spv"; done
run() { timeout 150 ./sdpa_bench $1 "$rounds" Apple "$2.spv:32" "${3:-${2}_plain}.spv:32"; }
for pass in 1 2; do
  echo "== pass $pass"
  for s in "2048 2048 32 8" "512 512 32 8" "128 2048 32 8" "2048 4096 32 8" "2048 2048 16 16"; do run "$s" shared; done
  for s in "2101 2101 32 8" "1000 1027 32 8" "65 135 32 8"; do run "$s" tail; done
  for s in "2048 2048 32 8" "512 512 32 8" "2048 4096 32 8"; do run "$s" rs; done
  for s in "2101 2101 32 8" "1000 1027 32 8"; do run "$s" rs_tail; done
done
[ "$rounds" = 0 ] && { echo "compiled in $work"; exit 0; }
echo "== controls: each must differ from the shipped kernel"
for m in layout key; do
  if run "512 512 32 8" shared "broken_$m"; then echo "broken_$m passed"; exit 1; fi
done
