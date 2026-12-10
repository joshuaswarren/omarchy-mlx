#!/usr/bin/env bash
# #2114 on the 13-inch M1 after the shared sum-of-squares fix. From the CS2 tree built by rb-build.sh in rb-cs2 (second run):
# tests/test_inkling_conv_sdpa_decode.py must fail on the old head 8b17dcf (venv-rpc) on the q tie case only and pass
# on CS2 (venv-cs2, release wheel built here); tests/test_inkling_relmask_norm.py must pass on CS2; the call captured
# on the 16-inch M1 Max (cs-call.npz) must replay bit-equal on CS2. Exit 1 when a step fails.
set -uo pipefail
RB=$HOME/scratch/work
MAIN_SHA=66561d4d22769075616e8bb3fa4d3abd17c00018
CS2_SHA=4c66f6a115475f7b729da4af612158ec199842b5
OLD_SHA=8b17dcfcb6f268ef8f8b39134570ecb8b2ed5d9d
T=$RB/rb-cs2/tree
CS=tests/test_inkling_conv_sdpa_decode.py
REL=tests/test_inkling_relmask_norm.py
grep -qx "$MAIN_SHA $CS2_SHA" "$RB/rb-cs2/rb-build.done" || { echo "refuse: rb-cs2 holds no build of both"; exit 1; }
test "$(git -C "$T" rev-parse HEAD)" = "$CS2_SHA" || { echo "refuse: $T is not at $CS2_SHA"; exit 1; }
echo "host $(hostname) kernel $(uname -r) boot $(cat /proc/sys/kernel/random/boot_id)"
pacman -Q vulkan-aurora linux-aurora
sha256sum cs_repro.py cs-call.npz
V2=$RB/venv-cs2
[ ! -e "$V2" ] || { echo "refuse: $V2 exists"; exit 1; }
w=$(ls "$RB"/rb-cs2/wheels/mlx_omarchy-*+"${CS2_SHA:0:7}"-cp314-cp314-linux_aarch64.whl)
s=$(ls "$RB"/rb-cs2/wheels/mlx-*+"${CS2_SHA:0:7}"-py3-none-any.whl)
sha256sum "$w" "$s"
python3 -m venv --system-site-packages "$V2"
"$V2/bin/python" -m pip install -q --no-deps "$w" "$s" 2>&1 | grep -v '^\[notice\]'
for pair in "venv-rpc:$OLD_SHA" "venv-cs2:$CS2_SHA"; do
  v=${pair%%:*}
  sha=${pair#*:}
  out=$("$RB/$v/bin/python" "$T/scripts/mlx_provenance.py")
  echo "$v: $(printf '%s\n' "$out" | grep -E '"(verified|dist_version)"' | tr -d '\n ')"
  if ! printf '%s\n' "$out" | grep -q '"verified": "match"' || ! printf '%s\n' "$out" | grep -q "+${sha:0:7}"; then
    echo "provenance failed"
    exit 1
  fi
done
cd "$T" || exit 1
# run VENV TEST TAG: pytest TEST in VENV, logged to cs-TAG.log
run() {
  echo "== $2 $1"
  timeout 900 "$RB/$1/bin/python" -m pytest -q -rA "$2" > "$RB/cs-$3.log" 2>&1
  echo "pytest exit $?" >> "$RB/cs-$3.log"
  grep -E '^provenance:|PASSED|SKIPPED|FAILED|passed|failed|skipped|differs from|no longer rounds|pytest exit' \
    "$RB/cs-$3.log" | cut -c1-400
}
run venv-rpc "$CS" old
run venv-cs2 "$CS" new
run venv-cs2 "$REL" rel
if grep -q "^pytest exit 0$" "$RB/cs-old.log"; then
  echo "8b17dcf passes $CS: the q tie case does not catch the old sum order"
  exit 1
fi
grep -q "differs from the unfused step: {'S': 33, 'window': 1024, 'R': 1024, 'boundary': False, 'q_tie': True," \
  "$RB/cs-old.log" || { echo "8b17dcf fails $CS on another case"; exit 1; }
for tag in new rel; do
  grep -q "^pytest exit 0$" "$RB/cs-$tag.log" && grep -q "2 passed" "$RB/cs-$tag.log" ||
    { echo "CS2 fails cs-$tag"; exit 1; }
done
echo "== replay"
"$V2/bin/python" "$RB/cs_repro.py" "$RB/cs-call.npz" 2>&1 | grep -v '^\[omarchy\]'
rc=${PIPESTATUS[0]}
echo "replay exit $rc"
[ "$rc" = 0 ] || exit 1
echo "== done"
