#!/usr/bin/env bash
# receipt fields for omarchy-mlx#1996 on the 16-inch M1 Max. Firmware and Vulkan device identity on both
# drivers; the test case 'inkling_relative_attention prefill matches the composed float32 reference' at d9d174b
# with MLX_OMARCHY_TRACE_DISPATCH=1 (kernel ids at d9d174b: 1197 = InklingRelAttentionPrefillCoopmat8BF16,
# 936 = InklingRelAttentionPrefillCoopmat16BF16); then a Vulkan device reopen in a new process. The guard row
# holds /tmp/m1-gpu.lock.
set -uo pipefail
: "${WORK:?set WORK to the work directory}"
RAT_SHA=d9d174b9694e4007b284ece26bd6bdc74966145d
B=$WORK/cra
T=$B/base/.work/build-doctest/tests/omarchy/omarchy_sdpa_split_tests
[ "$(git -C "$B/base" rev-parse HEAD)" = "$RAT_SHA" ] || { echo "refuse: cra/base is not $RAT_SHA"; exit 1; }
sha256sum "$T"
echo "source $(git -C "$B/base" log -1 --format='%H %s')"
echo "kernel $(uname -r) boot $(cat /proc/sys/kernel/random/boot_id)"
for f in os-fw-version system-fw-version m1n1-stage2-version; do
  echo "firmware $f: $(tr -d '\0' < "/proc/device-tree/chosen/asahi,$f")"
done
pacman -Q vulkan-aurora omarchy-mlx-vulkan linux-aurora
for icd in /usr/share/vulkan/icd.d/asahi_icd.aarch64.json /usr/lib/omarchy-mlx/vulkan/honeykrisp_icd.aarch64.json; do
  log=$B/rat-trace-$(basename "$icd" .json).log
  echo "== icd $icd"
  VK_ICD_FILENAMES=$icd vulkaninfo --summary 2>/dev/null |
    grep -E '^\s*(apiVersion|driverVersion|deviceName|driverID|driverName|driverInfo|conformanceVersion)\s*='
  VK_ICD_FILENAMES=$icd MLX_OMARCHY_TRACE_DISPATCH=1 timeout 300 "$T" \
    -tc='inkling_relative_attention prefill matches the composed float32 reference' > "$log" 2>&1
  echo "test exit $?"
  grep -E '^\[doctest\] (test cases|assertions|Status)' "$log"
  echo "dispatches kernel=1197 (8x8x8): $(grep -c 'DISPATCH kernel=1197 ' "$log")"
  echo "dispatches kernel=936 (16x16x16): $(grep -c 'DISPATCH kernel=936 ' "$log")"
  grep -m2 'DISPATCH kernel=1197 ' "$log"
  echo "== reopen icd $icd"
  VK_ICD_FILENAMES=$icd vulkaninfo --summary > "$B/rat-reopen.log" 2>&1
  echo "reopen exit $? $(grep -m1 -E '^\s*deviceName\s*=' "$B/rat-reopen.log")"
done
echo "== done"
