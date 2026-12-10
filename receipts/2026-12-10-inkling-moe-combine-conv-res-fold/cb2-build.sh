#!/usr/bin/env bash
# Release wheel for the MoE combine -> post-MLP conv-res fold with the prescan-gate fix: f097d970 (the change on
# main 07508f38; the same patch as PR head 5bb819de on 3795c0a1) built in cra/head, copied to cb-wheels with a venv
# (cra/venv-cbh2) carrying mlx-lm 0.32.0 patched by its own tree's series, then omarchy_fused_chain_tests at the same
# commit. The main side is cra/venv-cbm from cb-build.sh. ccache stays off. A class=build row: no GPU work.
set -euo pipefail
: "${WORK:?set WORK to the work directory}"
HEAD_SHA=${1:?usage: cb2-build.sh HEAD_SHA}
REPO=https://github.com/joshuaswarren/omarchy-mlx.git
B=$WORK/cra
LMWHL=$WORK/wheels/mlx_lm-0.32.0-py3-none-any.whl
export CCACHE_DISABLE=1
export MLX_OMARCHY_WHOLE_BUNDLE_DIR=/usr/lib/omarchy-mlx/venv/lib/python3.14/site-packages/mlx/share/mlx-omarchy/parakeet-1/bundles/parakeet-encoder-whole
avail=$(df -B1G --output=avail / | tail -1 | tr -d ' ')
echo "disk avail ${avail} GiB"
[ "$avail" -ge 6 ] || { echo "refuse: ${avail} GiB free, need 6"; exit 1; }
rm -f "$B/cb2-build.done"
tree=$B/head
venv=$B/venv-cbh2
[ ! -e "$venv" ] || { echo "refuse: $venv exists"; exit 1; }
git -C "$tree" fetch -q --depth 1 "$REPO" "$HEAD_SHA"
git -C "$tree" checkout -q --detach FETCH_HEAD
test "$(git -C "$tree" rev-parse HEAD)" = "$HEAD_SHA"
echo "source head $(git -C "$tree" log -1 --format='%H %s')"
(cd "$tree" && bash scripts/prepare-mlx.sh) > "$B/cb2-prepare.log" 2>&1
(cd "$tree" && bash scripts/build-wheel.sh) > "$B/cb2-wheel.log" 2>&1
w=$(ls "$tree"/dist/mlx_omarchy-*+"${HEAD_SHA:0:7}"-cp314-cp314-linux_aarch64.whl)
s=$(ls "$tree"/dist/mlx-*+"${HEAD_SHA:0:7}"-py3-none-any.whl)
cp "$w" "$s" "$WORK/cb-wheels/"
python3 -m venv --system-site-packages "$venv"
printf '%s\n' /usr/lib/omarchy-mlx/venv/lib/python3.14/site-packages \
  > "$venv/lib/python3.14/site-packages/omarchy-system-deps.pth"
"$venv/bin/python" -m pip install -q --no-deps "$w" "$s" "$LMWHL" 2>&1 | grep -v '^\[notice\]' || true
(cd "$tree" && bash scripts/apply-mlx-lm-patches.sh "$venv") > "$B/cb2-apply.log" 2>&1
tail -2 "$B/cb2-apply.log"
if grep -q "does not apply" "$B/cb2-apply.log"; then
  echo "refuse: patch series did not apply"
  exit 1
fi
cd "$tree"
if [ ! -f .work/build-doctest/build.ninja ]; then
  cmake -S .work/mlx -B .work/build-doctest -G Ninja \
    -DMLX_BUILD_OMARCHY=ON -DMLX_BUILD_CPU=ON \
    -DMLX_BUILD_METAL=OFF -DMLX_BUILD_CUDA=OFF \
    -DMLX_BUILD_TESTS=ON -DMLX_BUILD_EXAMPLES=OFF \
    -DMLX_BUILD_BENCHMARKS=OFF \
    -DCMAKE_BUILD_TYPE=Release > "$B/cb2-tbuild-cmake.log" 2>&1
fi
ninja -C .work/build-doctest omarchy_fused_chain_tests > "$B/cb2-tbuild-ninja.log" 2>&1
find .work/build-doctest -name omarchy_fused_chain_tests -type f -exec sha256sum {} +
sha256sum "$WORK"/cb-wheels/*+"${HEAD_SHA:0:7}"-*.whl
echo "$HEAD_SHA" > "$B/cb2-build.done"
df -B1M / | tail -1
echo "== build done"
