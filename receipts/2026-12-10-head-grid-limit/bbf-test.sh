#!/usr/bin/env bash
# One fused-chain case 20 times under main's battery build (RB/bb-main) and the encoder grid guard's (RB/bb-eg3) on the
# 13-inch M1 (G13G): its single-element mismatch showed up only in the guard's battery run, and the guard changes no
# dispatch under 65536 workgroups, so the count per build tells a flaky case from a regression. Exit 1 when a binary
# cannot run the case.
set -uo pipefail
RB=${RB:?set RB to the work directory}
CASE='fused trio override plans the rope pair with the gemv route off'
export VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/asahi_icd.aarch64.json
cd "$RB" || exit 1
echo "kernel $(uname -r) boot $(cat /proc/sys/kernel/random/boot_id)"
for dir in bb-main bb-eg3; do
  bin=$(grep omarchy_fused_chain_tests "$dir/bb-binaries.txt")
  echo "$dir build $(cat "$dir/bb-build.done") $(sha256sum "$bin" | cut -c1-16)"
  pass=0 fail=0
  for i in $(seq 1 20); do
    timeout 120 "$bin" -tc="$CASE" > "bbf-$dir-$i.log" 2>&1
    rc=$?
    case $rc in
      0) pass=$((pass + 1)) ;;
      1) fail=$((fail + 1)); grep -m2 -E 'values:|logged:' "bbf-$dir-$i.log" | tr '\n' ' '; echo ;;
      *) echo "run $i exit $rc"; tail -3 "bbf-$dir-$i.log"; exit 1 ;;
    esac
  done
  echo "$dir: $pass passed, $fail failed of 20"
done
