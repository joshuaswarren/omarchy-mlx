#!/usr/bin/env bash
# omarchy_qmm_geometry_tests and omarchy_capability_sim_tests at main 378d1940 (the base of d7590af6, whose test
# binaries ran r4-geom.sh) in cra/head, for a same-base comparison of the geometry and capability-sim results.
# ccache stays off. A class=build row: no GPU work.
set -euo pipefail
: "${WORK:?set WORK to the work directory}"
SHA=${1:?usage: r4m-build.sh SHA}
REPO=https://github.com/joshuaswarren/omarchy-mlx.git
B=$WORK/cra
export CCACHE_DISABLE=1
avail=$(df -B1G --output=avail / | tail -1 | tr -d ' ')
echo "disk avail ${avail} GiB"
[ "$avail" -ge 6 ] || { echo "refuse: ${avail} GiB free, need 6"; exit 1; }
rm -f "$B/r4m-build.done"
tree=$B/head
git -C "$tree" fetch -q --depth 1 "$REPO" "$SHA"
git -C "$tree" checkout -q --detach FETCH_HEAD
test "$(git -C "$tree" rev-parse HEAD)" = "$SHA"
echo "source head $(git -C "$tree" log -1 --format='%H %s')"
(cd "$tree" && bash scripts/prepare-mlx.sh) > "$B/r4m-prepare.log" 2>&1
cd "$tree"
ninja -C .work/build-doctest omarchy_qmm_geometry_tests omarchy_capability_sim_tests > "$B/r4m-ninja.log" 2>&1
find .work/build-doctest -name 'omarchy_qmm_geometry_tests' -type f -exec sha256sum {} +
find .work/build-doctest -name 'omarchy_capability_sim_tests' -type f -exec sha256sum {} +
echo "$SHA" > "$B/r4m-build.done"
df -B1M / | tail -1
echo "== build done"
