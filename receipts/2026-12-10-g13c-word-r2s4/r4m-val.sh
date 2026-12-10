#!/usr/bin/env bash
# The main 378d1940 test binaries (cra/head/.work/build-doctest) on the 16-inch M1 Max (G13C), as r4-geom.sh ran the
# d7590af6 binaries: omarchy_qmm_geometry_tests with the defaults, then omarchy_capability_sim_tests once per
# profile it lists. System Vulkan ICD.
set -uo pipefail
: "${WORK:?set WORK to the work directory}"
B=$WORK/cra
T=$B/head/.work/build-doctest/tests/omarchy
export VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/asahi_icd.aarch64.json
cd "$WORK" || exit 1
grep -q "^378d1940148" "$B/r4m-build.done" || { echo "refuse: build not done"; exit 1; }
test "$(git -C "$B/head" rev-parse HEAD)" = "$(cat "$B/r4m-build.done")" || { echo "head moved"; exit 1; }
sha256sum "$T/omarchy_qmm_geometry_tests" "$T/omarchy_capability_sim_tests"
echo "kernel $(uname -r) boot $(cat /proc/sys/kernel/random/boot_id)"
echo "== geometry, main defaults"
timeout 900 "$T/omarchy_qmm_geometry_tests" > "$WORK/r4m-geom.log" 2>&1
echo "exit $?"
grep -E '^FAIL|GEOM-TEST' "$WORK/r4m-geom.log"
echo "== capability sim profiles"
profiles=$("$T/omarchy_capability_sim_tests" 2>&1 | sed -n 's/^profiles: //p')
for p in $profiles; do
  timeout 900 "$T/omarchy_capability_sim_tests" "$p" > "$WORK/r4m-capsim-$p.log" 2>&1
  rc=$?
  echo "$p exit $rc $(grep -E '^\[doctest\] (test cases|assertions)' "$WORK/r4m-capsim-$p.log" | tr -s ' ' | tr '\n' ' ')"
done
echo "== done load $(cut -d' ' -f1-3 /proc/loadavg)"
