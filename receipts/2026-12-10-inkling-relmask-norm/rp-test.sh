#!/usr/bin/env bash
# Two Inkling decode PRs on the 13-inch M1. Release wheels built here by rb-build.sh in rb-rp1: #2108 RN_SHA
# (venv-rpn), the #2112 exactness fix FIX_SHA (venv-rpf) and the conv SDPA lever CS_SHA, stacked on the fix (venv-rpc).
# From the CS tree (its tests/test_inkling_relmask_norm.py is the fix's): the relmask test must fail on #2108 on the
# boundary rel row case (L 1, S 48) only and pass on the fix and on CS; tests/test_inkling_conv_sdpa_decode.py must
# pass on CS. Exit 1 when a step fails.
set -uo pipefail
RB=$HOME/scratch/work
MAIN_SHA=cf9e151f358f99b3447aecc2aa9028538c4dd006
RN_SHA=041e06fb5f149193bbad118ff9945e18de35434a
FIX_SHA=8eba6d5b1896dbf11d55d31a863916a5c9609bde
CS_SHA=8b17dcfcb6f268ef8f8b39134570ecb8b2ed5d9d
T=$RB/rb-rp1/tree
REL=tests/test_inkling_relmask_norm.py
CS=tests/test_inkling_conv_sdpa_decode.py
grep -qx "$MAIN_SHA $RN_SHA $FIX_SHA $CS_SHA" "$RB/rb-rp1/rb-build.done" || { echo "refuse: rb-rp1 holds no build of all four"; exit 1; }
test "$(git -C "$T" rev-parse HEAD)" = "$CS_SHA" || { echo "refuse: $T is not at $CS_SHA"; exit 1; }
echo "host $(hostname) kernel $(uname -r) boot $(cat /proc/sys/kernel/random/boot_id)"
pacman -Q vulkan-aurora linux-aurora
vulkaninfo --summary 2>/dev/null | grep -E '^\s*(deviceName|driverName|driverInfo)\s*='
for side in n f c; do
  case "$side" in n) sha=$RN_SHA ;; f) sha=$FIX_SHA ;; *) sha=$CS_SHA ;; esac
  venv=$RB/venv-rp$side
  [ ! -e "$venv" ] || { echo "refuse: $venv exists"; exit 1; }
  w=$(ls "$RB"/rb-rp1/wheels/mlx_omarchy-*+"${sha:0:7}"-cp314-cp314-linux_aarch64.whl)
  s=$(ls "$RB"/rb-rp1/wheels/mlx-*+"${sha:0:7}"-py3-none-any.whl)
  sha256sum "$w" "$s"
  python3 -m venv --system-site-packages "$venv"
  "$venv/bin/python" -m pip install -q --no-deps "$w" "$s" 2>&1 | grep -v '^\[notice\]'
  out=$("$venv/bin/python" "$T/scripts/mlx_provenance.py" --expect-wheel "$w")
  echo "venv-rp$side: $(printf '%s\n' "$out" | grep -E '"(verified|dist_version)"' | tr -d '\n ')"
  if ! printf '%s\n' "$out" | grep -q '"verified": "match"' || ! printf '%s\n' "$out" | grep -q "+${sha:0:7}"; then
    echo "provenance failed"
    exit 1
  fi
done
cd "$T" || exit 1
# run SIDE TEST TAG: pytest TEST in venv-rpSIDE, logged to rp-TAG-SIDE.log
run() {
  echo "== $2 venv-rp$1"
  timeout 900 "$RB/venv-rp$1/bin/python" -m pytest -q -rA "$2" > "$RB/rp-$3-$1.log" 2>&1
  echo "pytest exit $?" >> "$RB/rp-$3-$1.log"
  grep -E '^provenance:|PASSED|SKIPPED|FAILED|passed|failed|skipped|differs from|pytest exit' "$RB/rp-$3-$1.log" |
    cut -c1-400
}
run n "$REL" rel
run f "$REL" rel
run c "$REL" rel
run c "$CS" cs
for side in f c; do
  grep -q "^pytest exit 0$" "$RB/rp-rel-$side.log" && grep -q "2 passed" "$RB/rp-rel-$side.log" ||
    { echo "venv-rp$side fails $REL"; exit 1; }
done
if grep -q "^pytest exit 0$" "$RB/rp-rel-n.log"; then
  echo "#2108 passes $REL: the boundary case does not catch the reassociation"
  exit 1
fi
grep -q "differs from norm -> mask: {'L': 1, 'S': 48," "$RB/rp-rel-n.log" ||
  { echo "#2108 fails $REL on another case"; exit 1; }
grep -q "^pytest exit 0$" "$RB/rp-cs-c.log" && grep -q "2 passed" "$RB/rp-cs-c.log" ||
  { echo "CS fails $CS"; exit 1; }
echo "== done"
