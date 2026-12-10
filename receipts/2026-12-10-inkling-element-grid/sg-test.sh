#!/usr/bin/env bash
# Inkling element kernels past 65535 workgroups on the 13-inch M1. Release wheels built here by rb-build.sh: main
# MAIN_SHA (tree rb-fm1, venv-sgm) and the fix FIX_SHA (tree rb-sg1, venv-sgf). Both venvs run, from the fix tree,
# tests/test_inkling_element_grid_limit.py (main must fail it: the encoder refuses each grid; the fix must pass it)
# and the tests that call these ops as references (test_sdpa_outgate_multitoken.py, test_sdpa_split_ms_p2_outgate.py,
# test_gather_fp_swiglu.py; the fix must not fail more than main). Exit 1 when a step fails.
set -uo pipefail
RB=${WORK:?set WORK to the work directory}
MAIN_SHA=c27a9f9104d4471d2625f9bfebb22738a58b0c0c
FIX_SHA=9f8ea98acb56a553acd3c1204a6fd3d7d01dfdd8
T=$RB/rb-sg1/tree
NEW=tests/test_inkling_element_grid_limit.py
REF="tests/test_sdpa_outgate_multitoken.py tests/test_sdpa_split_ms_p2_outgate.py tests/test_gather_fp_swiglu.py"
grep -q "^$MAIN_SHA$" "$RB/rb-fm1/rb-build.done" || { echo "refuse: rb-fm1 holds no $MAIN_SHA build"; exit 1; }
grep -q "^$FIX_SHA$" "$RB/rb-sg1/rb-build.done" || { echo "refuse: rb-sg1 holds no $FIX_SHA build"; exit 1; }
test "$(git -C "$T" rev-parse HEAD)" = "$FIX_SHA" || { echo "refuse: $T is not at $FIX_SHA"; exit 1; }
echo "host $(hostname) kernel $(uname -r) boot $(cat /proc/sys/kernel/random/boot_id)"
pacman -Q vulkan-aurora linux-aurora
vulkaninfo --summary 2>/dev/null | grep -E '^\s*(deviceName|driverName|driverInfo)\s*='
for side in m f; do
  if [ "$side" = m ]; then sha=$MAIN_SHA; wd=$RB/rb-fm1/wheels; else sha=$FIX_SHA; wd=$RB/rb-sg1/wheels; fi
  venv=$RB/venv-sg$side
  [ ! -e "$venv" ] || { echo "refuse: $venv exists"; exit 1; }
  w=$(ls "$wd"/mlx_omarchy-*+"${sha:0:7}"-cp314-cp314-linux_aarch64.whl)
  s=$(ls "$wd"/mlx-*+"${sha:0:7}"-py3-none-any.whl)
  sha256sum "$w" "$s"
  python3 -m venv --system-site-packages "$venv"
  "$venv/bin/python" -m pip install -q --no-deps "$w" "$s" 2>&1 | grep -v '^\[notice\]'
  out=$("$venv/bin/python" "$T/scripts/mlx_provenance.py" --expect-wheel "$w")
  echo "venv-sg$side: $(printf '%s\n' "$out" | grep -E '"(verified|dist_version)"' | tr -d '\n ')"
  if ! printf '%s\n' "$out" | grep -q '"verified": "match"' || ! printf '%s\n' "$out" | grep -q "+${sha:0:7}"; then
    echo "provenance failed"
    exit 1
  fi
done
cd "$T" || exit 1
for side in m f; do
  echo "== $NEW venv-sg$side"
  timeout 900 "$RB/venv-sg$side/bin/python" -m pytest -q -rA "$NEW" > "$RB/sg-new-$side.log" 2>&1
  echo "pytest exit $?" >> "$RB/sg-new-$side.log"
  grep -E '^provenance:|passed|failed|refuse|workgroups for a kernel|pytest exit' "$RB/sg-new-$side.log" | cut -c1-300
done
grep -q "^pytest exit 0$" "$RB/sg-new-f.log" || { echo "the fix fails $NEW"; exit 1; }
if grep -q "^pytest exit 0$" "$RB/sg-new-m.log"; then
  echo "main passes $NEW: the test does not reach the grid limit"
  exit 1
fi
for side in m f; do
  echo "== reference tests venv-sg$side"
  # shellcheck disable=SC2086
  timeout 1500 "$RB/venv-sg$side/bin/python" -m pytest -q -rfE $REF > "$RB/sg-ref-$side.log" 2>&1
  echo "pytest exit $?" >> "$RB/sg-ref-$side.log"
  grep -E '^FAILED|^ERROR|passed|failed|pytest exit' "$RB/sg-ref-$side.log" | cut -c1-200
done
fails() { grep -E '^(FAILED|ERROR) ' "$1" | cut -d' ' -f2 | sort; }
extra=$(comm -13 <(fails "$RB/sg-ref-m.log") <(fails "$RB/sg-ref-f.log"))
[ -z "$extra" ] || { echo "the fix fails reference tests main passes: $extra"; exit 1; }
echo "== done"
