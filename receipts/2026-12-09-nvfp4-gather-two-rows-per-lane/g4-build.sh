#!/usr/bin/env bash
# omarchy_matmul_family_tests at 78b8fa7 (the fp gather and Group4 default expectations follow the direct site;
# the product code is the same as 1035e23) on the 16-inch M1 Max, built in cra/head. ccache stays off. A class=build
# row: no GPU work.
set -euo pipefail
: "${WORK:?set WORK to the work directory}"
HEAD_SHA=78b8fa71cbc5980f1fa6379b6da93d6fd755b173
REPO=https://github.com/joshuaswarren/omarchy-mlx.git
B=$WORK/cra
export CCACHE_DISABLE=1
rm -f "$B/g4-build.done"
git -C "$B/head" fetch -q --depth 1 "$REPO" "$HEAD_SHA"
git -C "$B/head" checkout -q --detach FETCH_HEAD
test "$(git -C "$B/head" rev-parse HEAD)" = "$HEAD_SHA"
echo "source $(git -C "$B/head" log -1 --format='%H %s')"
(cd "$B/head" && bash scripts/prepare-mlx.sh) > "$B/g4-prepare.log" 2>&1
ninja -C "$B/head/.work/build-doctest" omarchy_matmul_family_tests > "$B/g4-ninja.log" 2>&1
sha256sum "$B/head/.work/build-doctest/tests/omarchy/omarchy_matmul_family_tests"
echo "$HEAD_SHA" > "$B/g4-build.done"
echo "== build done"
