#!/usr/bin/env bash
# The standing M1 battery and the capability-simulation profile matrix of one battery build on the 13-inch M1 (G13G),
# to compare the encoder grid guard's failures with main's on the same host.
# usage: RB=... bbx-test.sh DIR LABEL [battery|capsim|both]
#   DIR: the bb-build.sh work dir under RB (bb-eg3 = the guard, bb-main = main); binaries from DIR/bb-binaries.txt.
#   battery: each binary but omarchy_capability_sim_tests, 15 minutes each: the doctest summary and each failing case.
#   capsim: omarchy_capability_sim_tests once per profile it lists, 15 minutes each: the doctest summary and failures.
# Logs go to RB/bbx-LABEL-<binary or profile>.log. Exit 1 when a log holds the guard's refusal text.
set -uo pipefail
RB=${RB:?set RB to the work directory}
DIR=${1:?usage: bbx-test.sh DIR LABEL [battery|capsim|both]}
LABEL=${2:?usage: bbx-test.sh DIR LABEL [battery|capsim|both]}
MODE=${3:-both}
REFUSAL='maps each workgroup to fixed work'
export HF_HUB_OFFLINE=1 VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/asahi_icd.aarch64.json
cd "$RB" || exit 1
echo "kernel $(uname -r) boot $(cat /proc/sys/kernel/random/boot_id) build $(cat "$DIR/bb-build.done")"
echo "tree head $(git -C "$DIR/bbtree" rev-parse HEAD)"
pacman -Q vulkan-aurora linux-aurora
fail=0

# report LOG NAME RC: the doctest summary and each failing case of one run
report() {
  echo "$2 exit $3: $(grep -E '^\[doctest\] test cases:' "$1" | tail -1)"
  grep -E '^.*TEST CASE:' "$1" | sed 's/^.*TEST CASE: */  FAILED: /' | sort -u
  if grep -q "$REFUSAL" "$1"; then
    echo "  REFUSAL in $2:"
    grep -B3 "$REFUSAL" "$1" | head -20
    fail=1
  fi
}

if [ "$MODE" = battery ] || [ "$MODE" = both ]; then
  echo "== battery"
  while read -r bin; do
    name=$(basename "$bin")
    [ "$name" = omarchy_capability_sim_tests ] && continue
    timeout 900 "$bin" > "bbx-$LABEL-$name.log" 2>&1
    report "bbx-$LABEL-$name.log" "$name" "$?"
  done < "$DIR/bb-binaries.txt"
fi
if [ "$MODE" = capsim ] || [ "$MODE" = both ]; then
  echo "== capability simulation matrix"
  sim=$(grep omarchy_capability_sim_tests "$DIR/bb-binaries.txt")
  profiles=$("$sim" 2>&1 | sed -n 's/^profiles: //p')
  [ -n "$profiles" ] || { echo "no profile list"; exit 1; }
  for p in $profiles; do
    timeout 900 "$sim" "$p" > "bbx-$LABEL-sim-$p.log" 2>&1
    report "bbx-$LABEL-sim-$p.log" "sim $p" "$?"
  done
fi
echo "== done $LABEL fail=$fail"
exit "$fail"
