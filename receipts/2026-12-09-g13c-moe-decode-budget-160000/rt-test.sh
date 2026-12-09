#!/usr/bin/env bash
# omarchy_runtime_tests at 3594509 (G13C moe_decode_budget 160000) on the 16-inch M1 Max: the two test cases that
# pin the batch budgets, then the whole binary. The guard row holds /tmp/m1-gpu.lock.
set -uo pipefail
: "${WORK:?set WORK to the work directory}"
RT_SHA=3594509e54336c28f82d039bbe3a9350de3b4d1d
T=$WORK/cra/base/.work/build-doctest/tests/omarchy/omarchy_runtime_tests
[ "$(git -C "$WORK/cra/base" rev-parse HEAD)" = "$RT_SHA" ] || { echo "refuse: cra/base is not $RT_SHA"; exit 1; }
grep -q "^$RT_SHA " "$WORK/cra/rt-build.done" 2>/dev/null || { echo "refuse: build not done"; exit 1; }
sha256sum "$T"
echo "kernel $(uname -r) boot $(cat /proc/sys/kernel/random/boot_id)"
export VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/asahi_icd.aarch64.json
echo "== budget cases"
timeout 120 "$T" -tc='submission-cap default resolves per calibrated board,work budget resolves per device name*'
echo "exit $?"
echo "== whole binary"
timeout 900 "$T" > "$WORK/cra/rt-all.log" 2>&1
echo "exit $?"
grep -E '^\[doctest\] (test cases|assertions|Status)' "$WORK/cra/rt-all.log"
grep -E 'ERROR:|FATAL|TEST CASE:' "$WORK/cra/rt-all.log" | head -40
echo "== done"
