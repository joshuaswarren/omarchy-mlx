#!/usr/bin/env bash
# The greedy head's X-grid fix on the 13-inch M1 (G13G): main MAIN_SHA (RB/venv-g4m) against FIX_SHA (RB/venv-g4f).
# Venvs from the release wheels in RB/rb-eg1/wheels and RB/rb-gg4/wheels (no-deps installs on the system omarchy-mlx
# site-packages); tests from the FIX_SHA tree. Then:
#   1. identity and provenance;
#   2. tests/test_greedy_word_grid_limit.py under main and under the fix: the fix must pass; main's result is recorded;
#   3. gg_fits_probe.py under both: the word route still serves N 32768 and 151936 at K 2560 with the composed token;
#   4. tests/test_greedy_fused_identity.py under the fix (the K 2048 subgroup route);
#   5. a Vulkan device reopen in a new process.
# Exit 1 when a step the fix must pass fails. System Vulkan ICD. The guard row holds the Apple GPU lock.
set -uo pipefail
RB=${RB:?set RB to the work directory}
MAIN_SHA=3af3f7ffb3c0ec82f9b4f88156fb7f650491c837
FIX_SHA=b921aa688610338d8f12b17325c34e2b092efdbb
TREE=$RB/rb-gg4/tree
export HF_HUB_OFFLINE=1 VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/asahi_icd.aarch64.json
[ "$(git -C "$TREE" rev-parse HEAD)" = "$FIX_SHA" ] || { echo "refuse: $TREE is not $FIX_SHA"; exit 1; }
cd "$RB" || exit 1

# mkvenv NAME WHEEL_DIR SHORT: a venv with that build's mlx and mlx_omarchy wheels
mkvenv() {
  local v=$RB/$1
  [ -e "$v" ] && { echo "refuse: $v exists"; return 1; }
  python3 -m venv --system-site-packages "$v" || return 1
  printf '%s\n' /usr/lib/omarchy-mlx/venv/lib/python3.14/site-packages \
    > "$v/lib/python3.14/site-packages/omarchy-system-deps.pth"
  "$v/bin/python" -m pip install -q --no-deps "$2"/mlx_omarchy-*+"$3"-cp314-cp314-linux_aarch64.whl \
    "$2"/mlx-*+"$3"-py3-none-any.whl 2>&1 | grep -v '^\[notice\]'
  return "${PIPESTATUS[0]}"
}
mkvenv venv-g4m "$RB/rb-eg1/wheels" "${MAIN_SHA:0:7}" || { echo "venv-g4m failed"; exit 1; }
mkvenv venv-g4f "$RB/rb-gg4/wheels" "${FIX_SHA:0:7}" || { echo "venv-g4f failed"; exit 1; }

sha256sum gg_fits_probe.py "$TREE/tests/test_greedy_word_grid_limit.py" "$TREE/tests/test_greedy_fused_identity.py" \
  rb-eg1/wheels/*+"${MAIN_SHA:0:7}"-*.whl rb-gg4/wheels/*.whl
echo "kernel $(uname -r) boot $(cat /proc/sys/kernel/random/boot_id)"
pacman -Q vulkan-aurora linux-aurora
for pair in "venv-g4m rb-eg1/wheels ${MAIN_SHA:0:7}" "venv-g4f rb-gg4/wheels ${FIX_SHA:0:7}"; do
  read -r v dir short <<< "$pair"
  w=$(ls "$dir"/mlx_omarchy-*+"$short"-cp314-cp314-linux_aarch64.whl)
  out=$("$RB/$v/bin/python" "$TREE/scripts/mlx_provenance.py" --expect-wheel "$w")
  echo "$v: $(printf '%s\n' "$out" | grep -E '"(verified|dist_version)"' | tr -d '\n ')"
  if ! printf '%s\n' "$out" | grep -q '"verified": "match"' || ! printf '%s\n' "$out" | grep -q "+$short"; then
    echo "provenance failed"
    exit 1
  fi
done
echo "cc1plus processes: $(pgrep -c cc1plu[s])"

echo "== test_greedy_word_grid_limit.py"
for v in venv-g4m venv-g4f; do
  timeout 1200 "$RB/$v/bin/python" -m pytest -q -s -p no:cacheprovider -rA \
    "$TREE/tests/test_greedy_word_grid_limit.py" > "gg4-grid-$v.log" 2>&1
  rc=$?
  echo "$v exit $rc:"
  grep -E '^(PASSED|FAILED|ERROR) |^provenance:|[0-9]+ (passed|failed)' "gg4-grid-$v.log" | cut -c1-400
  [ "$v" = venv-g4f ] && [ "$rc" != 0 ] && exit 1
done

echo "== gg_fits_probe.py"
for v in venv-g4m venv-g4f; do
  timeout 900 "$RB/$v/bin/python" -u gg_fits_probe.py > "gg4-fits-$v.log" 2>&1
  rc=$?
  cat "gg4-fits-$v.log"
  echo "$v exit $rc"
  [ "$v" = venv-g4f ] && [ "$rc" != 0 ] && exit 1
done

echo "== test_greedy_fused_identity.py under venv-g4f"
timeout 900 "$RB/venv-g4f/bin/python" -u "$TREE/tests/test_greedy_fused_identity.py" > gg4-fused.log 2>&1
rc=$?
grep -E '^(PASS|FAIL)' gg4-fused.log
echo "fused identity exit $rc"
[ "$rc" = 0 ] || exit 1

echo "== reopen"
timeout 120 "$RB/venv-g4f/bin/python" -c "import mlx.core as mx; a = mx.ones(4); mx.eval(a); print('reopen', mx.default_device(), a.sum().item())"
rc=$?
echo "reopen exit $rc"
[ "$rc" = 0 ] || exit 1
echo "== done load $(cut -d' ' -f1-3 /proc/loadavg)"
