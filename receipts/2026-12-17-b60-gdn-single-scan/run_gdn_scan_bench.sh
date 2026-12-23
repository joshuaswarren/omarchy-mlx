#!/usr/bin/env bash
# Raw-Vulkan GDN prefill scan bench on captured model inputs: the 64-token chunked two-pass scan against the
# single-pass scan (chunk = T) and other chunk sizes, with the hoisted-products shader at requiredSubgroupSize 16
# (what the backend pins it to). Every candidate's bf16 outputs and final state are compared bit for bit with the
# baseline (64-token chunks); snapshots are compared when the chunk count matches.
#
# Required environment:
#   SHADERS   dir holding gated_delta_prefill.comp
#   BENCH_SRC gdn_prefill_bench.c
#   CAP_DIR   one call dir of a dump written by capture_gdn_inputs.py (e.g. cap/call10)
# Optional: T (default 1024; must match the dump), HV (default 32), WORK (default ./gdn-scan-work)
set -eu
: "${SHADERS:?}" "${BENCH_SRC:?}" "${CAP_DIR:?}"
T="${T:-1024}"; HV="${HV:-32}"; WORK="${WORK:-./gdn-scan-work}"
mkdir -p "$WORK"
export VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/intel_icd.json
glslc -O --target-env=vulkan1.3 "$SHADERS/gated_delta_prefill.comp" -o "$WORK/hoist.spv"
gcc -O2 -o "$WORK/gdn_bench" "$BENCH_SRC" -lvulkan
echo "== T=$T Hv=$HV: baseline 64-token chunks, then chunk = T, 512, 256"
GDN_SG=16 GDN_CAP_DIR="$CAP_DIR" "$WORK/gdn_bench" "$T" "$HV" 4 \
  "$WORK/hoist.spv" "$WORK/hoist.spv:4:$T" "$WORK/hoist.spv:4:512" "$WORK/hoist.spv:4:256" | tail -8
