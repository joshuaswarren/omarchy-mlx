#!/usr/bin/env bash
# o_proj conv-res fold (aa308c09) on the 13-inch M1: omarchy_fused_chain_tests built by rt-build.sh in rb-oc3. Runs the
# fold case five times (fresh random inputs in each process: the fold is bit-exact against the unfolded chain), the
# case where it replays or declines off its contract, the existing conv-norm NormApply and MoE combine fold cases, then
# the fold case once more with the driver's compiled code dumped (AGX_MESA_DEBUG=shaders, Mesa shader cache off) for
# the split kernel's and the recompute consumers' sum-of-squares order, then the whole suite (logged). Exit 1 when a
# named case fails.
set -uo pipefail
RB=$HOME/scratch/work
SHA=aa308c09db99ee253f3ef70f06e256b4c0794762
T=$RB/rb-oc3/tree
grep -q "^$SHA omarchy_fused_chain_tests$" "$RB/rb-oc3/rt-build.done" || { echo "refuse: no fused chain build"; exit 1; }
test "$(git -C "$T" rev-parse HEAD)" = "$SHA" || { echo "refuse: $T is not at $SHA"; exit 1; }
echo "host $(hostname) kernel $(uname -r) boot $(cat /proc/sys/kernel/random/boot_id)"
pacman -Q vulkan-aurora linux-aurora
vulkaninfo --summary 2>/dev/null | grep -E '^\s*(deviceName|driverName|driverInfo)\s*='
cd "$T" || exit 1
fc=$(find .work/build-doctest -name omarchy_fused_chain_tests -type f | head -1)
sha256sum "$fc"
rc_all=0
FOLD="eager o_proj GEMV folds the post-attention conv-norm split"
for tc in "$FOLD" "$FOLD" "$FOLD" "$FOLD" "$FOLD" \
  "eager o_proj conv-norm fold replays or declines off its contract" \
  "eager conv-norm NormApply folds into the depth-attention load" \
  "eager conv-norm NormApply fold shares the conv-res with the combine fold" \
  "eager conv-norm NormApply fold applies late or declines off its contract" \
  "eager moe combine folds into the post-mlp conv-res split"; do
  echo "== $tc"
  timeout 900 "$fc" -tc="$tc" > "$RB/oc-case.log" 2>&1
  rc=$?
  grep -E '^\[doctest\] (test cases|assertions|Status)' "$RB/oc-case.log"
  grep -B2 -A8 'ERROR:' "$RB/oc-case.log" | head -30
  echo "case exit $rc"
  [ "$rc" = 0 ] || rc_all=1
done
echo "== compiled code of the fold case"
AGX_MESA_DEBUG=shaders MESA_SHADER_CACHE_DISABLE=true timeout 900 "$fc" -tc="$FOLD" > "$RB/oc-nir3.txt" 2>&1
echo "dump exit $?; $(wc -l < "$RB/oc-nir3.txt") lines"
echo "== fused chain suite"
timeout 2400 "$fc" > "$RB/oc-fc-all.log" 2>&1
echo "suite exit $?"
grep -E '^\[doctest\] (test cases|assertions|Status)' "$RB/oc-fc-all.log"
grep -A1 'TEST CASE:' "$RB/oc-fc-all.log" | grep -E 'TEST CASE' | sort -u | head -30
echo "== done"
[ "$rc_all" = 0 ] || exit 1
