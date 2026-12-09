#!/usr/bin/env bash
# Two release wheels on the 16-inch M1 Max for a distinct-build A/B, in the cra checkouts:
#   cra/head -> a558b8d (the nvfp4 lanes gather loads the next weight and scale words first; parent main 740cc11):
#               the wheel and omarchy_matmul_family_tests;
#   cra/base -> main 740cc11: the wheel.
# Both wheels go to pd-wheels; new venvs cra/venv-pm (main) and cra/venv-ph (head) with mlx-lm 0.32.0 patched by
# each tree's series. ccache stays off. A class=build row: no GPU work.
set -euo pipefail
: "${WORK:?set WORK to the work directory}"
HEAD_SHA=a558b8d2402dbc18023b873e3abe864ef232ceb0
BASE_SHA=740cc11b7e5662ae04c633603fc0119de876ee78
REPO=https://github.com/joshuaswarren/omarchy-mlx.git
B=$WORK/cra
LMWHL=$WORK/wheels/mlx_lm-0.32.0-py3-none-any.whl
export CCACHE_DISABLE=1
export MLX_OMARCHY_WHOLE_BUNDLE_DIR=/usr/lib/omarchy-mlx/venv/lib/python3.14/site-packages/mlx/share/mlx-omarchy/parakeet-1/bundles/parakeet-encoder-whole
avail=$(df -B1G --output=avail / | tail -1 | tr -d ' ')
echo "disk avail ${avail} GiB"
[ "$avail" -ge 12 ] || { echo "refuse: ${avail} GiB free, need 12"; exit 1; }
for v in venv-pm venv-ph; do
  [ ! -e "$B/$v" ] || { echo "refuse: $B/$v exists"; exit 1; }
done
rm -f "$B/pd-build.done"

# checkout DIR SHA: a shallow fetch of exactly SHA, checked out detached
checkout() {
  git -C "$1" fetch -q --depth 1 "$REPO" "$2"
  git -C "$1" checkout -q --detach FETCH_HEAD
  test "$(git -C "$1" rev-parse HEAD)" = "$2"
  echo "source $1 $(git -C "$1" log -1 --format='%H %s')"
}

# wheel TREE SHA VENV: build TREE's release wheel, copy it to pd-wheels, and install it into a new VENV
wheel() {
  local w s
  (cd "$B/$1" && bash scripts/build-wheel.sh) > "$B/$1.pd-wheel.log" 2>&1
  w=$(ls "$B/$1"/dist/mlx_omarchy-*+"${2:0:7}"-cp314-cp314-linux_aarch64.whl)
  s=$(ls "$B/$1"/dist/mlx-*+"${2:0:7}"-py3-none-any.whl)
  cp "$w" "$s" "$WORK/pd-wheels/"
  python3 -m venv --system-site-packages "$B/$3"
  printf '%s\n' /usr/lib/omarchy-mlx/venv/lib/python3.14/site-packages \
    > "$B/$3/lib/python3.14/site-packages/omarchy-system-deps.pth"
  "$B/$3/bin/python" -m pip install -q --no-deps "$w" "$s" "$LMWHL" 2>&1 | grep -v '^\[notice\]' || true
  (cd "$B/$1" && bash scripts/apply-mlx-lm-patches.sh "$B/$3") > "$B/$3-apply.log" 2>&1
  if grep -q "does not apply" "$B/$3-apply.log"; then
    echo "refuse: patch series did not apply in $3"
    exit 1
  fi
}

mkdir -p "$WORK/pd-wheels"
checkout "$B/head" "$HEAD_SHA"
(cd "$B/head" && bash scripts/prepare-mlx.sh) > "$B/pd-prepare.log" 2>&1
ninja -C "$B/head/.work/build-doctest" omarchy_matmul_family_tests > "$B/pd-ninja.log" 2>&1
sha256sum "$B/head/.work/build-doctest/tests/omarchy/omarchy_matmul_family_tests"
wheel head "$HEAD_SHA" venv-ph
checkout "$B/base" "$BASE_SHA"
wheel base "$BASE_SHA" venv-pm
sha256sum "$WORK"/pd-wheels/*.whl
du -sh "$B"
df -B1M / | tail -1
echo "$HEAD_SHA $BASE_SHA" > "$B/pd-build.done"
echo "== build done"
