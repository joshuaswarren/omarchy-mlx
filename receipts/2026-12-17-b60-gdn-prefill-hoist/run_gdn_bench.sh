#!/usr/bin/env bash
# Raw-Vulkan GDN prefill scan bench on captured model inputs (pass 0 / pass 1 times, bit-identity).
# Compares the previous build (-DLEGACY_PRODUCTS=1) with the hoisted build, at
# requiredSubgroupSize unpinned (driver choice), 32 (what the backend pins by default) and 16.
#
# Required environment:
#   SHADERS   dir holding gated_delta_prefill.comp
#   BENCH_SRC gdn_prefill_bench.c
#   CAP_DIR   one call dir of a dump written by capture_gdn_inputs.py (e.g. cap/call10)
# Optional: T (default 1024), HV (default 32), WORK (default ./gdn-bench-work)
set -eu
: "${SHADERS:?}" "${BENCH_SRC:?}" "${CAP_DIR:?}"
T="${T:-1024}"; HV="${HV:-32}"; WORK="${WORK:-./gdn-bench-work}"
mkdir -p "$WORK"
export VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/intel_icd.json
glslc -O --target-env=vulkan1.3 -DLEGACY_PRODUCTS=1 "$SHADERS/gated_delta_prefill.comp" -o "$WORK/legacy.spv"
glslc -O --target-env=vulkan1.3 "$SHADERS/gated_delta_prefill.comp" -o "$WORK/hoist.spv"
gcc -O2 -o "$WORK/gdn_bench" "$BENCH_SRC" -lvulkan
for sg in 0 32 16; do
  echo "== requiredSubgroupSize pin: $sg (0 = unpinned)"
  GDN_SG=$sg GDN_CAP_DIR="$CAP_DIR" "$WORK/gdn_bench" "$T" "$HV" 4 "$WORK/legacy.spv" "$WORK/hoist.spv" | tail -5
done
