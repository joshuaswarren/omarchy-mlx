#!/usr/bin/env bash
# Release wheel of 1035e23 (the nvfp4 lanes-8 gather takes 2 rows per lane from 6 index rows; parent main 6ae77c7)
# on the 16-inch M1 Max, built in cra/head with omarchy_matmul_family_tests, copied to g2-wheels, and a new venv
# cra/venv-g2h with it and mlx-lm 0.32.0 patched by the same tree's series. The main 6ae77c7 side is cra/venv-rm,
# built by an earlier row from cra/base (its wheel is in rm-wheels). ccache stays off. A class=build row: no GPU work.
set -euo pipefail
: "${WORK:?set WORK to the work directory}"
HEAD_SHA=1035e2342b597efb311a1f5cb4b306458bedca7b
REPO=https://github.com/joshuaswarren/omarchy-mlx.git
B=$WORK/cra
V=$B/venv-g2h
LMWHL=$WORK/wheels/mlx_lm-0.32.0-py3-none-any.whl
export CCACHE_DISABLE=1
export MLX_OMARCHY_WHOLE_BUNDLE_DIR=/usr/lib/omarchy-mlx/venv/lib/python3.14/site-packages/mlx/share/mlx-omarchy/parakeet-1/bundles/parakeet-encoder-whole
avail=$(df -B1G --output=avail / | tail -1 | tr -d ' ')
echo "disk avail ${avail} GiB"
[ "$avail" -ge 10 ] || { echo "refuse: ${avail} GiB free, need 10"; exit 1; }
[ ! -e "$V" ] || { echo "refuse: $V exists"; exit 1; }
rm -f "$B/g2-build.done"
git -C "$B/head" fetch -q --depth 1 "$REPO" "$HEAD_SHA"
git -C "$B/head" checkout -q --detach FETCH_HEAD
test "$(git -C "$B/head" rev-parse HEAD)" = "$HEAD_SHA"
echo "source $(git -C "$B/head" log -1 --format='%H %s')"
(cd "$B/head" && bash scripts/prepare-mlx.sh) > "$B/g2-prepare.log" 2>&1
ninja -C "$B/head/.work/build-doctest" omarchy_matmul_family_tests > "$B/g2-ninja.log" 2>&1
sha256sum "$B/head/.work/build-doctest/tests/omarchy/omarchy_matmul_family_tests"
(cd "$B/head" && bash scripts/build-wheel.sh) > "$B/g2-wheel.log" 2>&1
mkdir -p "$WORK/g2-wheels"
W=$(ls "$B"/head/dist/mlx_omarchy-*+"${HEAD_SHA:0:7}"-cp314-cp314-linux_aarch64.whl)
S=$(ls "$B"/head/dist/mlx-*+"${HEAD_SHA:0:7}"-py3-none-any.whl)
cp "$W" "$S" "$WORK/g2-wheels/"
sha256sum "$WORK"/g2-wheels/*.whl "$WORK"/rm-wheels/*+6ae77c7-*.whl
python3 -m venv --system-site-packages "$V"
printf '%s\n' /usr/lib/omarchy-mlx/venv/lib/python3.14/site-packages > "$V/lib/python3.14/site-packages/omarchy-system-deps.pth"
"$V/bin/python" -m pip install -q --no-deps "$W" "$S" "$LMWHL" 2>&1 | grep -v '^\[notice\]' || true
(cd "$B/head" && bash scripts/apply-mlx-lm-patches.sh "$V") > "$B/g2-apply.log" 2>&1
tail -2 "$B/g2-apply.log"
if grep -q "does not apply" "$B/g2-apply.log"; then
  echo "refuse: patch series did not apply"
  exit 1
fi
echo "$HEAD_SHA" > "$B/g2-build.done"
du -sh "$B"
df -B1M / | tail -1
echo "== build done"
