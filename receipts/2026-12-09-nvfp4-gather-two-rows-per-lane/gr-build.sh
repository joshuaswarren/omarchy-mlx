#!/usr/bin/env bash
# Experiment wheel of 4bc7a92 (MLX_OMARCHY_GATHER_NVFP4_RPL=2s8|2s4|4s4: the lanes-8 nvfp4 gather with 2 or 4 rows per
# lane; parent main 6ae77c7) on the 16-inch M1 Max, built in cra/base, copied to gr-wheels, and a new venv cra/venv-g
# with it and mlx-lm 0.32.0 patched by the same tree's series. ccache stays off.
# A class=build row: no GPU work.
set -euo pipefail
: "${WORK:?set WORK to the work directory}"
PF_SHA=4bc7a9225538f6f071a1dceec89e48ab4d1fec61
REPO=https://github.com/joshuaswarren/omarchy-mlx.git
B=$WORK/cra
V=$B/venv-g
LMWHL=$WORK/wheels/mlx_lm-0.32.0-py3-none-any.whl
export CCACHE_DISABLE=1
export MLX_OMARCHY_WHOLE_BUNDLE_DIR=/usr/lib/omarchy-mlx/venv/lib/python3.14/site-packages/mlx/share/mlx-omarchy/parakeet-1/bundles/parakeet-encoder-whole
avail=$(df -B1G --output=avail / | tail -1 | tr -d ' ')
echo "disk avail ${avail} GiB"
[ "$avail" -ge 10 ] || { echo "refuse: ${avail} GiB free, need 10"; exit 1; }
[ ! -e "$V" ] || { echo "refuse: $V exists"; exit 1; }
rm -f "$B/gr-build.done"
git -C "$B/base" fetch -q --depth 1 "$REPO" "$PF_SHA"
git -C "$B/base" checkout -q --detach FETCH_HEAD
test "$(git -C "$B/base" rev-parse HEAD)" = "$PF_SHA"
echo "source $(git -C "$B/base" log -1 --format='%H %s')"
(cd "$B/base" && bash scripts/build-wheel.sh) > "$B/gr-wheel.log" 2>&1
mkdir -p "$WORK/gr-wheels"
W=$(ls "$B"/base/dist/mlx_omarchy-*+"${PF_SHA:0:7}"-cp314-cp314-linux_aarch64.whl)
S=$(ls "$B"/base/dist/mlx-*+"${PF_SHA:0:7}"-py3-none-any.whl)
cp "$W" "$S" "$WORK/gr-wheels/"
sha256sum "$WORK"/gr-wheels/*.whl
python3 -m venv --system-site-packages "$V"
printf '%s\n' /usr/lib/omarchy-mlx/venv/lib/python3.14/site-packages > "$V/lib/python3.14/site-packages/omarchy-system-deps.pth"
"$V/bin/python" -m pip install -q --no-deps "$W" "$S" "$LMWHL" 2>&1 | grep -v '^\[notice\]' || true
(cd "$B/base" && bash scripts/apply-mlx-lm-patches.sh "$V") > "$B/gr-apply.log" 2>&1
tail -2 "$B/gr-apply.log"
if grep -q "does not apply" "$B/gr-apply.log"; then
  echo "refuse: patch series did not apply"
  exit 1
fi
echo "$PF_SHA" > "$B/gr-build.done"
du -sh "$B"
df -B1M / | tail -1
echo "== build done"
