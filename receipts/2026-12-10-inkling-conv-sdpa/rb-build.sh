#!/usr/bin/env bash
# Release wheels of omarchy-mlx commits, built one after the other in one tree on this host for use on the 16-inch
# M1 Max (same Omarchy toolchain: gcc 16.1.1, cmake 4.5.1, shaderc 2026.4, glslang 1.4.363, Python 3.14.10).
# CMAKE_BUILD_PARALLEL_LEVEL defaults to 4 here to bound compiler memory. A class=build row: no GPU work. A commit
# whose two wheels are already in $WORK/wheels is not built again.
set -euo pipefail
: "${WORK:=$HOME/scratch/work}"
[ "$#" -ge 1 ] || { echo "usage: rb-build.sh SHA..."; exit 2; }
REPO=https://github.com/joshuaswarren/omarchy-mlx.git
tree=$WORK/tree
export CCACHE_DISABLE=1
export CMAKE_BUILD_PARALLEL_LEVEL=${CMAKE_BUILD_PARALLEL_LEVEL:-4}
export MLX_OMARCHY_WHOLE_BUNDLE_DIR=/usr/lib/omarchy-mlx/venv/lib/python3.14/site-packages/mlx/share/mlx-omarchy/parakeet-1/bundles/parakeet-encoder-whole
avail=$(df -B1G --output=avail / | tail -1 | tr -d ' ')
echo "host $(hostname) kernel $(uname -r) disk avail ${avail} GiB jobs $CMAKE_BUILD_PARALLEL_LEVEL"
[ "$avail" -ge 8 ] || { echo "refuse: ${avail} GiB free, need 8"; exit 1; }
pacman -Q gcc cmake shaderc glslang ninja python
mkdir -p "$WORK/wheels"
[ -d "$tree/.git" ] || git init -q "$tree"
echo running > "$WORK/rb-build.done"
for sha in "$@"; do
  if compgen -G "$WORK/wheels/mlx_omarchy-*+${sha:0:7}-cp314-cp314-linux_aarch64.whl" > /dev/null &&
    compgen -G "$WORK/wheels/mlx-*+${sha:0:7}-py3-none-any.whl" > /dev/null; then
    echo "have ${sha:0:7}: $WORK/wheels holds both wheels"
    continue
  fi
  git -C "$tree" fetch -q --depth 1 "$REPO" "$sha"
  git -C "$tree" checkout -q --detach FETCH_HEAD
  test "$(git -C "$tree" rev-parse HEAD)" = "$sha"
  echo "source head $(git -C "$tree" log -1 --format='%H %s') at $(date -u +%T)"
  if ! (cd "$tree" && bash scripts/build-wheel.sh) > "$WORK/build-${sha:0:7}.log" 2>&1; then
    tail -20 "$WORK/build-${sha:0:7}.log"
    echo "refuse: build of ${sha:0:7} failed"
    exit 1
  fi
  cp "$tree"/dist/mlx_omarchy-*+"${sha:0:7}"-cp314-cp314-linux_aarch64.whl \
    "$tree"/dist/mlx-*+"${sha:0:7}"-py3-none-any.whl "$WORK/wheels/"
  echo "built ${sha:0:7} at $(date -u +%T)"
done
sha256sum "$WORK"/wheels/*.whl
echo "$*" > "$WORK/rb-build.done"
echo "== build done"
