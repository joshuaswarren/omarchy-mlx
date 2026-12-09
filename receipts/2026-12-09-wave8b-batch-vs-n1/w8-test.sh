#!/usr/bin/env bash
# The rewritten tests/test_wave8b_mg_router_batch8.py (every token of an N <= 8 MessageGatePost, MessageGatePreDown
# and MoeRouter batch against its own N == 1 call) on the 16-inch M1 Max, with the main 6ae77c7 wheel (cra/venv-rm):
#   1. firmware, package and Vulkan device identity;
#   2. --require-runtime as written;
#   3. a copy that keeps MLX_OMARCHY_MG_POST_BATCH=0 in its child (N >= 2 posts then take the PostSg32 walk, which
#      is not the N == 1 kernel), to show that the check fails on a real batch/single bit difference;
#   4. mg_trace.py: the kernels each batch call and its first token's N == 1 call dispatch;
#   5. a Vulkan device reopen in a new process.
# The files the test reads sit in w8b with their repository paths. The guard row holds /tmp/m1-gpu.lock.
set -uo pipefail
: "${WORK:?set WORK to the work directory}"
T=$WORK/w8b
R=$T/receipts/2026-12-09-wave8b-batch-vs-n1
PY=$WORK/cra/venv-rm/bin/python
export HF_HUB_OFFLINE=1 VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/asahi_icd.aarch64.json
cd "$T" || exit 1
sha256sum tests/test_wave8b_mg_router_batch8.py scripts/mlx_provenance.py "$R/mg_trace.py" \
  overlay/mlx/backend/omarchy/compute.h
echo "kernel $(uname -r) boot $(cat /proc/sys/kernel/random/boot_id)"
for f in os-fw-version system-fw-version m1n1-stage2-version; do
  echo "firmware $f: $(tr -d '\0' < "/proc/device-tree/chosen/asahi,$f")"
done
pacman -Q vulkan-aurora linux-aurora
vulkaninfo --summary 2>/dev/null |
  grep -E '^\s*(apiVersion|driverVersion|deviceName|driverID|driverName|driverInfo|conformanceVersion)\s*='
echo "== as written"
timeout 300 "$PY" tests/test_wave8b_mg_router_batch8.py --require-runtime 2>&1 | grep -vE '^\[notice\]|^\[omarchy\] warning'
echo "exit ${PIPESTATUS[0]}"
echo "== MLX_OMARCHY_MG_POST_BATCH=0 kept in the child (expected to fail)"
sed 's/^for name in ("MLX_OMARCHY_MG_POST_BATCH", /for name in (/' tests/test_wave8b_mg_router_batch8.py \
  > tests/test_wave8b_keep_post_batch.py
grep -c '^for name in ("MLX_OMARCHY_MG_PREDOWN"' tests/test_wave8b_keep_post_batch.py
MLX_OMARCHY_MG_POST_BATCH=0 timeout 300 "$PY" tests/test_wave8b_keep_post_batch.py --require-runtime 2>&1 \
  | grep -vE '^\[notice\]|^\[omarchy\] warning' | tail -8
echo "exit ${PIPESTATUS[0]}"
echo "== dispatch trace (batch call, then the first token's N == 1 call)"
timeout 300 "$PY" "$R/mg_trace.py" overlay/mlx/backend/omarchy/compute.h
echo "exit $?"
echo "== reopen"
vulkaninfo --summary > "$WORK/w8-reopen.log" 2>&1
echo "reopen exit $? $(grep -m1 -E '^\s*deviceName\s*=' "$WORK/w8-reopen.log")"
