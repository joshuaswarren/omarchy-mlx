#!/usr/bin/env bash
# The compute-grid guard GUARD_SHA on the 13-inch M1 (G13G): no caller that the standing battery and three models reach
# may ask a kernel that never reads gl_NumWorkGroups for more than 65535 workgroups on a dimension.
#   bb-test.sh battery: the standing M1 battery binaries of GUARD_SHA (RB/bb-eg3/bb-binaries.txt), 15 minutes each:
#     the doctest summary per binary and each output line with the refusal text; then the new grid case alone.
#   bb-test.sh models: RB/venv-eg from the GUARD_SHA release wheels (RB/rb-eg2/wheels), its provenance, bb_models.py
#     (an 8192-token prefill and 16 greedy tokens for three cached models), and a device reopen in a new process.
# The guard changes one thing: such a grid throws for a fixed-mapping kernel instead of being clamped. So a battery
# failure without the refusal text is not the guard's; the log keeps it for the record. Exit 1 when the refusal text
# appears, the new grid case fails, or a model run fails. System Vulkan ICD. The guard row holds the Apple GPU lock.
set -uo pipefail
RB=${RB:?set RB to the work directory}
MODE=${1:?usage: bb-test.sh battery|models}
GUARD_SHA=fd21a3a083e7f57a9158c9972fd3524f411acb35
TREE=$RB/bb-eg3/bbtree
REFUSAL='maps each workgroup to fixed work'
NEW_CASE='a grid past 65535 workgroups runs clamped only for a kernel that strides over it'
export HF_HUB_OFFLINE=1 VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/asahi_icd.aarch64.json
[ "$(git -C "$TREE" rev-parse HEAD)" = "$GUARD_SHA" ] || { echo "refuse: $TREE is not $GUARD_SHA"; exit 1; }
cd "$RB" || exit 1
echo "kernel $(uname -r) boot $(cat /proc/sys/kernel/random/boot_id)"
pacman -Q vulkan-aurora linux-aurora
echo "cc1plus processes: $(pgrep -c cc1plu[s])"
fail=0

if [ "$MODE" = battery ]; then
  xargs sha256sum < bb-eg3/bb-binaries.txt | sed "s|$TREE/||"
  while read -r bin; do
    name=$(basename "$bin")
    timeout 900 "$bin" > "bb-$name.log" 2>&1
    rc=$?
    echo "$name exit $rc: $(grep -E '^\[doctest\] test cases:' "bb-$name.log" | tail -1)"
    if grep -q "$REFUSAL" "bb-$name.log"; then
      echo "  REFUSAL in $name:"
      grep -B3 "$REFUSAL" "bb-$name.log" | head -40
      fail=1
    fi
    [ "$rc" = 0 ] || grep -E '(TEST CASE:|ERROR:|FATAL)' "bb-$name.log" | head -20
  done < bb-eg3/bb-binaries.txt
  if grep -l "$NEW_CASE" bb-omarchy_*.log; then
    echo "the new refusal case failed"
    fail=1
  fi
  prim=$(grep omarchy_primitive_tests bb-eg3/bb-binaries.txt)
  timeout 600 "$prim" -tc="$NEW_CASE" > bb-new-case.log 2>&1
  echo "new case alone exit $?: $(grep -E '^\[doctest\] (test cases|assertions):' bb-new-case.log | tr '\n' ' ')"
  grep -Eq '^\[doctest\] test cases: +1 \| +1 passed \| +0 failed' bb-new-case.log || fail=1
elif [ "$MODE" = models ]; then
  v=$RB/venv-eg
  [ -e "$v" ] && { echo "refuse: $v exists"; exit 1; }
  python3 -m venv --system-site-packages "$v" || exit 1
  printf '%s\n' /usr/lib/omarchy-mlx/venv/lib/python3.14/site-packages \
    > "$v/lib/python3.14/site-packages/omarchy-system-deps.pth"
  "$v/bin/python" -m pip install -q --no-deps \
    rb-eg2/wheels/mlx_omarchy-*+"${GUARD_SHA:0:7}"-cp314-cp314-linux_aarch64.whl \
    rb-eg2/wheels/mlx-*+"${GUARD_SHA:0:7}"-py3-none-any.whl 2>&1 | grep -v '^\[notice\]'
  [ "${PIPESTATUS[0]}" = 0 ] || { echo "venv-eg failed"; exit 1; }
  sha256sum bb_models.py rb-eg2/wheels/*+"${GUARD_SHA:0:7}"-*.whl
  w=$(ls rb-eg2/wheels/mlx_omarchy-*+"${GUARD_SHA:0:7}"-cp314-cp314-linux_aarch64.whl)
  out=$("$v/bin/python" "$TREE/scripts/mlx_provenance.py" --expect-wheel "$w")
  echo "venv-eg: $(printf '%s\n' "$out" | grep -E '"(verified|dist_version)"' | tr -d '\n ')"
  if ! printf '%s\n' "$out" | grep -q '"verified": "match"' || ! printf '%s\n' "$out" | grep -q "+${GUARD_SHA:0:7}"; then
    echo "provenance failed"
    exit 1
  fi
  if ! timeout 1200 "$v/bin/python" -u bb_models.py mlx-community/Qwen3-4B-Instruct-2507-4bit \
    mlx-community/Llama-3.2-3B-Instruct-4bit mlx-community/Qwen3.5-4B-MLX-4bit > bb-models.log 2>&1; then
    fail=1
  fi
  grep -E '^(PASS|FAIL)' bb-models.log
  echo "== reopen"
  timeout 120 "$v/bin/python" -c \
    'import mlx.core as mx; a = mx.ones((4,)); mx.eval(a + 1); print("reopen ok", mx.default_device())' || fail=1
else
  echo "usage: bb-test.sh battery|models"
  exit 2
fi
echo "== done $MODE fail=$fail"
exit "$fail"
