#!/usr/bin/env bash
set -euo pipefail

DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO="$(cd "$DIR/../.." && pwd)"
SHADERS="$REPO/overlay/mlx/backend/omarchy/shaders"
SPV_DIR="/tmp/g51_spv"
BIN="/tmp/g51_bench_cycles"

mkdir -p "$SPV_DIR"

glslc -O --target-env=vulkan1.3 \
  "$SHADERS/hc_mix_down_gate_q4.comp" -o "$SPV_DIR/hc_mix_down_gate_q4.spv"

glslc -O --target-env=vulkan1.3 \
  -DUSE_BF16=1 -DUSE_SUBGROUP=1 -DQMM_VEC_Q4_WORD=1 -DQMM_VEC_MULTI=1 \
  -DROWS_PER_SLOT=2 -DSLOTS_PER_GROUP=15 -DQMM_W2=1 -DQMM_VEC_NO_SWIGLU=1 \
  -DQMM_W2_UPFRONT=1 -DQMM_FAST_ONLY=1 -DQMM_MULTI_4M_PLAIN=1 \
  "$SHADERS/qmm_vec.comp" -o "$SPV_DIR/qmm_multi_r2s15_4m.spv"

glslc -O --target-env=vulkan1.3 \
  -DUSE_BF16=1 -DUSE_SUBGROUP=1 -DQMM_VEC_Q4_WORD=1 -DQMM_VEC_MULTI=1 \
  -DROWS_PER_SLOT=2 -DSLOTS_PER_GROUP=16 -DQMM_W2=1 -DQMM_VEC_NO_SWIGLU=1 \
  -DQMM_W2_UPFRONT=1 -DQMM_FAST_ONLY=1 \
  "$SHADERS/qmm_vec.comp" -o "$SPV_DIR/qmm_multi_r2s16_up_fast.spv"

glslc -O --target-env=vulkan1.3 \
  "$SHADERS/hc_mix_up_combine_q4.comp" -o "$SPV_DIR/hc_mix_up_combine_q4.spv"

glslc -O --target-env=vulkan1.3 \
  -DUSE_BF16=1 -DUSE_SUBGROUP=1 -DQMM_VEC_Q4_WORD=1 \
  -DROWS_PER_SLOT=2 -DSLOTS_PER_GROUP=4 -DQMM_W2=1 -DQMM_W2_UPFRONT=1 \
  -DQMM_FAST_ONLY=1 -DQMM_WORD_BATCH1=1 \
  "$SHADERS/qmm_vec.comp" -o "$SPV_DIR/qmm_word_r2s4_b1.spv"

glslc -O --target-env=vulkan1.3 \
  "$SHADERS/qwen4_router_fused_topk.comp" -o "$SPV_DIR/qwen4_router_fused_topk.spv"

for f in "$SPV_DIR"/*.spv; do
  spirv-val "$f"
done

gcc -O2 -Wall -Wextra "$DIR/bench_cycles.c" -lvulkan -lm -o "$BIN"

VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/aurora_icd.aarch64.json \
MESA_SHADER_CACHE_DISABLE=true \
AGX_MESA_DEBUG=shaderdb \
  "$BIN" "$SPV_DIR" > "$DIR/m5max-cycles.json" 2> "$DIR/shaderdb.log"

coreglass agx-stats --expect 6 --json "$DIR/shaderdb.log" > "$DIR/agx-stats.json"
python3 "$REPO/scripts/ci/shaderstats.py" "$DIR/shaderdb.log" > "$DIR/shaderstats-summary.json"
cat "$DIR/m5max-cycles.json"
echo "=== SHADERDB ==="
cat "$DIR/shaderdb.log"
