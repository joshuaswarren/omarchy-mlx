#!/usr/bin/env bash
# Two release wheels on the 16-inch M1 Max, in the cra checkouts, for a distinct-build A/B:
#   cra/head -> 4035d3d (hoisted depth attention vec4 loads; parent main 3accd06):
#               the wheel and omarchy_sdpa_split_tests;
#   cra/base -> main 3accd06: the wheel.
# Both wheels go to dhd-wheels. ccache stays off. A class=build row: no GPU work.
set -euo pipefail
: "${WORK:?set WORK to the work directory}"
HEAD_SHA=4035d3d390d2dafb21a057424ed281779e5dc30b
BASE_SHA=3accd062c7c9d0e399207353542960b7418a0696
REPO=https://github.com/joshuaswarren/omarchy-mlx.git
B=$WORK/cra
export CCACHE_DISABLE=1
export MLX_OMARCHY_WHOLE_BUNDLE_DIR=/usr/lib/omarchy-mlx/venv/lib/python3.14/site-packages/mlx/share/mlx-omarchy/parakeet-1/bundles/parakeet-encoder-whole
avail=$(df -B1G --output=avail / | tail -1 | tr -d ' ')
echo "disk avail ${avail} GiB"
[ "$avail" -ge 12 ] || { echo "refuse: ${avail} GiB free, need 12"; exit 1; }
rm -f "$B/dhd-build.done"

# checkout DIR SHA: a shallow fetch of exactly SHA, checked out detached
checkout() {
  git -C "$1" fetch -q --depth 1 "$REPO" "$2"
  git -C "$1" checkout -q --detach FETCH_HEAD
  test "$(git -C "$1" rev-parse HEAD)" = "$2"
  echo "source $1 $(git -C "$1" log -1 --format='%H %s')"
}

# wheel DIR SHA: build the release wheel of DIR at SHA and copy it to dhd-wheels
wheel() {
  (cd "$1" && bash scripts/build-wheel.sh) > "$1.dhd-wheel.log" 2>&1
  cp "$1"/dist/mlx_omarchy-*+"${2:0:7}"-cp314-cp314-linux_aarch64.whl \
    "$1"/dist/mlx-*+"${2:0:7}"-py3-none-any.whl "$WORK/dhd-wheels/"
}

mkdir -p "$WORK/dhd-wheels"
checkout "$B/head" "$HEAD_SHA"
(cd "$B/head" && bash scripts/prepare-mlx.sh) > "$B/dhd-prepare.log" 2>&1
ninja -C "$B/head/.work/build-doctest" omarchy_sdpa_split_tests > "$B/dhd-ninja.log" 2>&1
sha256sum "$B/head/.work/build-doctest/tests/omarchy/omarchy_sdpa_split_tests"
wheel "$B/head" "$HEAD_SHA"
checkout "$B/base" "$BASE_SHA"
wheel "$B/base" "$BASE_SHA"
sha256sum "$WORK"/dhd-wheels/*.whl
du -sh "$B"
df -B1M / | tail -1
echo "$HEAD_SHA $BASE_SHA" > "$B/dhd-build.done"
echo "== build done"
