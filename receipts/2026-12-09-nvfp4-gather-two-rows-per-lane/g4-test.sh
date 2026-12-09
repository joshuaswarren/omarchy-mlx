#!/usr/bin/env bash
# omarchy_matmul_family_tests -tc='gather*' at 78b8fa7 on the 16-inch M1 Max (G13C): once on the device's own
# admissions and once with MLX_OMARCHY_CAPS_SIM=m5-g17c (the M5 Max device name and capability set on this GPU), so
# the fp gather kernel expectations are checked for G13C and G17C, and again under the simulation without the
# tile-route cases (they need 16x16x16 cooperative matrices this GPU lacks); then a Vulkan device reopen. System Vulkan ICD.
# The guard row holds /tmp/m1-gpu.lock.
set -uo pipefail
: "${WORK:?set WORK to the work directory}"
HEAD_SHA=78b8fa71cbc5980f1fa6379b6da93d6fd755b173
B=$WORK/cra
export VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/asahi_icd.aarch64.json
grep -q "^$HEAD_SHA$" "$B/g4-build.done" 2>/dev/null || { echo "refuse: build not done"; exit 1; }
[ "$(git -C "$B/head" rev-parse HEAD)" = "$HEAD_SHA" ] || { echo "refuse: cra/head is not $HEAD_SHA"; exit 1; }
T=$B/head/.work/build-doctest/tests/omarchy/omarchy_matmul_family_tests
sha256sum "$T"
echo "kernel $(uname -r) boot $(cat /proc/sys/kernel/random/boot_id)"
for sim in "" m5-g17c; do
  log=$WORK/g4-doctest${sim:+-$sim}.log
  echo "== gather* with MLX_OMARCHY_CAPS_SIM=${sim:-unset}"
  env ${sim:+MLX_OMARCHY_CAPS_SIM=$sim} timeout 1200 "$T" -tc='gather*' > "$log" 2>&1
  echo "exit $?"
  grep -E '^\[doctest\] (test cases|assertions|Status)|ERROR:|FATAL|CHECK_EQ|values: CHECK|TEST CASE:' "$log" \
    | head -24
done
echo "== gather* without *tile* with MLX_OMARCHY_CAPS_SIM=m5-g17c"
MLX_OMARCHY_CAPS_SIM=m5-g17c timeout 1200 "$T" -tc='gather*' -tce='*tile*' > "$WORK/g4-doctest-m5-notile.log" 2>&1
echo "exit $?"
grep -E '^\[doctest\] (test cases|assertions|Status)|ERROR:|FATAL|values: CHECK|TEST CASE:' "$WORK/g4-doctest-m5-notile.log" \
  | head -24
echo "== reopen"
vulkaninfo --summary > "$B/g4-reopen.log" 2>&1
echo "reopen exit $? $(grep -m1 -E '^\s*deviceName\s*=' "$B/g4-reopen.log")"
