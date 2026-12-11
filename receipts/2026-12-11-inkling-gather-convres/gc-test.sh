#!/usr/bin/env bash
# Expert output GEMM conv-res fold (SHA) on the 13-inch M1: omarchy_fused_chain_tests built by rt-build.sh in rb-gc1.
# Runs the fold case five times (fresh random inputs in each process: the fold is bit-exact against the unfolded
# chain), the case where it replays or declines off its contract, the existing combine, conv-norm NormApply and o_proj
# fold cases, then the fold case and the o_proj fold case once more with the driver's compiled code dumped
# (AGX_MESA_DEBUG=shaders, Mesa shader cache off) for the epilogues' and the split kernels' float order, then the whole
# suite (logged). Exit 1 when a named case fails.
set -uo pipefail
RB=$HOME/scratch/work
SHA=${1:?usage: gc-test.sh SHA}
T=$RB/rb-gc1/tree
grep -q "^$SHA omarchy_fused_chain_tests$" "$RB/rb-gc1/rt-build.done" || { echo "refuse: no fused chain build"; exit 1; }
test "$(git -C "$T" rev-parse HEAD)" = "$SHA" || { echo "refuse: $T is not at $SHA"; exit 1; }
echo "host $(hostname) kernel $(uname -r) boot $(cat /proc/sys/kernel/random/boot_id)"
pacman -Q vulkan-aurora linux-aurora
vulkaninfo --summary 2>/dev/null | grep -E '^\s*(deviceName|driverName|driverInfo)\s*='
cd "$T" || exit 1
fc=$(find .work/build-doctest -name omarchy_fused_chain_tests -type f | head -1)
sha256sum "$fc"
rc_all=0
FOLD="eager expert output GEMM folds the post-mlp combine conv-res split"
for tc in "$FOLD" "$FOLD" "$FOLD" "$FOLD" "$FOLD" \
  "eager expert output GEMM fold replays or declines off its contract" \
  "eager moe combine folds into the post-mlp conv-res split" \
  "eager moe combine fold replays or declines off its contract" \
  "eager conv-norm NormApply folds into the depth-attention load" \
  "eager conv-norm NormApply fold shares the conv-res with the combine fold" \
  "eager conv-norm NormApply fold applies late or declines off its contract" \
  "eager o_proj GEMV folds the post-attention conv-norm split" \
  "eager o_proj conv-norm fold replays or declines off its contract"; do
  echo "== $tc"
  timeout 900 "$fc" -tc="$tc" > "$RB/gc-case.log" 2>&1
  rc=$?
  grep -E '^\[doctest\] (test cases|assertions|Status)' "$RB/gc-case.log"
  grep -B2 -A8 'ERROR:' "$RB/gc-case.log" | head -30
  echo "case exit $rc"
  [ "$rc" = 0 ] || rc_all=1
done
echo "== compiled code of the fold cases"
AGX_MESA_DEBUG=shaders MESA_SHADER_CACHE_DISABLE=true timeout 900 "$fc" -tc="$FOLD" > "$RB/gc-nir.txt" 2>&1
echo "dump exit $?; $(wc -l < "$RB/gc-nir.txt") lines"
AGX_MESA_DEBUG=shaders MESA_SHADER_CACHE_DISABLE=true timeout 900 "$fc" \
  -tc="eager o_proj GEMV folds the post-attention conv-norm split" > "$RB/gc-nir-oproj.txt" 2>&1
echo "o_proj dump exit $?; $(wc -l < "$RB/gc-nir-oproj.txt") lines"
echo "== fused chain suite"
timeout 2400 "$fc" > "$RB/gc-fc-all.log" 2>&1
echo "suite exit $?"
grep -E '^\[doctest\] (test cases|assertions|Status)' "$RB/gc-fc-all.log"
grep -A1 'TEST CASE:' "$RB/gc-fc-all.log" | grep -E 'TEST CASE' | sort -u | head -30
echo "== done"
[ "$rc_all" = 0 ] || exit 1
