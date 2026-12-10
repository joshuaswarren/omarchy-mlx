#!/usr/bin/env bash
# Release wheels for the MoE combine -> post-MLP conv-res fold A/B on the 16-inch M1 Max: main 07508f38 in cra/base
# and the PR head in cra/head, each copied to cb-wheels with a venv (cra/venv-cbm, cra/venv-cbh) carrying mlx-lm
# 0.32.0 patched by its own tree's series. Then omarchy_fused_chain_tests at the head, configured as
# scripts/ropenormbatch_devbox_doctest.sh does (Release, tests on), for cb-test.sh. ccache stays off. A class=build
# row: no GPU work.
set -euo pipefail
: "${WORK:?set WORK to the work directory}"
BASE_SHA=07508f38dd0acc8f7fa263331ce9f0e058ccab9e
HEAD_SHA=${1:?usage: cb-build.sh HEAD_SHA}
REPO=https://github.com/joshuaswarren/omarchy-mlx.git
B=$WORK/cra
LMWHL=$WORK/wheels/mlx_lm-0.32.0-py3-none-any.whl
export CCACHE_DISABLE=1
export MLX_OMARCHY_WHOLE_BUNDLE_DIR=/usr/lib/omarchy-mlx/venv/lib/python3.14/site-packages/mlx/share/mlx-omarchy/parakeet-1/bundles/parakeet-encoder-whole
avail=$(df -B1G --output=avail / | tail -1 | tr -d ' ')
echo "disk avail ${avail} GiB"
[ "$avail" -ge 10 ] || { echo "refuse: ${avail} GiB free, need 10"; exit 1; }
rm -f "$B/cb-build.done"
mkdir -p "$WORK/cb-wheels"

# build TREE SHA VENV: checkout, prepare, wheel, venv with the tree's mlx-lm patch series
build() {
  local tree=$B/$1 sha=$2 venv=$B/$3 w s
  [ ! -e "$venv" ] || { echo "refuse: $venv exists"; exit 1; }
  git -C "$tree" fetch -q --depth 1 "$REPO" "$sha"
  git -C "$tree" checkout -q --detach FETCH_HEAD
  test "$(git -C "$tree" rev-parse HEAD)" = "$sha"
  echo "source $1 $(git -C "$tree" log -1 --format='%H %s')"
  (cd "$tree" && bash scripts/prepare-mlx.sh) > "$B/cb-$1-prepare.log" 2>&1
  (cd "$tree" && bash scripts/build-wheel.sh) > "$B/cb-$1-wheel.log" 2>&1
  w=$(ls "$tree"/dist/mlx_omarchy-*+"${sha:0:7}"-cp314-cp314-linux_aarch64.whl)
  s=$(ls "$tree"/dist/mlx-*+"${sha:0:7}"-py3-none-any.whl)
  cp "$w" "$s" "$WORK/cb-wheels/"
  python3 -m venv --system-site-packages "$venv"
  printf '%s\n' /usr/lib/omarchy-mlx/venv/lib/python3.14/site-packages \
    > "$venv/lib/python3.14/site-packages/omarchy-system-deps.pth"
  "$venv/bin/python" -m pip install -q --no-deps "$w" "$s" "$LMWHL" 2>&1 | grep -v '^\[notice\]' || true
  (cd "$tree" && bash scripts/apply-mlx-lm-patches.sh "$venv") > "$B/cb-$1-apply.log" 2>&1
  tail -2 "$B/cb-$1-apply.log"
  if grep -q "does not apply" "$B/cb-$1-apply.log"; then
    echo "refuse: patch series did not apply in $1"
    exit 1
  fi
}

build base "$BASE_SHA" venv-cbm
build head "$HEAD_SHA" venv-cbh
cd "$B/head"
if [ ! -f .work/build-doctest/build.ninja ]; then
  cmake -S .work/mlx -B .work/build-doctest -G Ninja \
    -DMLX_BUILD_OMARCHY=ON -DMLX_BUILD_CPU=ON \
    -DMLX_BUILD_METAL=OFF -DMLX_BUILD_CUDA=OFF \
    -DMLX_BUILD_TESTS=ON -DMLX_BUILD_EXAMPLES=OFF \
    -DMLX_BUILD_BENCHMARKS=OFF \
    -DCMAKE_BUILD_TYPE=Release > "$B/cb-tbuild-cmake.log" 2>&1
fi
ninja -C .work/build-doctest omarchy_fused_chain_tests > "$B/cb-tbuild-ninja.log" 2>&1
find .work/build-doctest -name omarchy_fused_chain_tests -type f -exec sha256sum {} +
sha256sum "$WORK"/cb-wheels/*.whl
echo "$HEAD_SHA" > "$B/cb-build.done"
df -B1M / | tail -1
echo "== build done"
