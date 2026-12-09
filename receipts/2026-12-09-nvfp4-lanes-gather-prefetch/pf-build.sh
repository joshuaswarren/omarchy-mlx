#!/usr/bin/env bash
# Experiment wheel of cdb585e (nvfp4 lanes gather: MLX_OMARCHY_GATHER_NVFP4_PREFETCH=1 loads the next weight and
# scale words first; parent main 740cc11) on the 16-inch M1 Max, built in cra/head, copied to pf-wheels, and a new
# venv cra/venv-p with it and mlx-lm 0.32.0 patched by the same tree's series. ccache stays off. A class=build row:
# no GPU work.
set -euo pipefail
: "${WORK:?set WORK to the work directory}"
PF_SHA=cdb585e5f73bb1dacbe165ef7dba2af91d245a26
REPO=https://github.com/joshuaswarren/omarchy-mlx.git
B=$WORK/cra
V=$B/venv-p
LMWHL=$WORK/wheels/mlx_lm-0.32.0-py3-none-any.whl
export CCACHE_DISABLE=1
export MLX_OMARCHY_WHOLE_BUNDLE_DIR=/usr/lib/omarchy-mlx/venv/lib/python3.14/site-packages/mlx/share/mlx-omarchy/parakeet-1/bundles/parakeet-encoder-whole
avail=$(df -B1G --output=avail / | tail -1 | tr -d ' ')
echo "disk avail ${avail} GiB"
[ "$avail" -ge 10 ] || { echo "refuse: ${avail} GiB free, need 10"; exit 1; }
[ ! -e "$V" ] || { echo "refuse: $V exists"; exit 1; }
rm -f "$B/pf-build.done"
git -C "$B/head" fetch -q --depth 1 "$REPO" "$PF_SHA"
git -C "$B/head" checkout -q --detach FETCH_HEAD
test "$(git -C "$B/head" rev-parse HEAD)" = "$PF_SHA"
echo "source $(git -C "$B/head" log -1 --format='%H %s')"
(cd "$B/head" && bash scripts/build-wheel.sh) > "$B/pf-wheel.log" 2>&1
mkdir -p "$WORK/pf-wheels"
W=$(ls "$B"/head/dist/mlx_omarchy-*+"${PF_SHA:0:7}"-cp314-cp314-linux_aarch64.whl)
S=$(ls "$B"/head/dist/mlx-*+"${PF_SHA:0:7}"-py3-none-any.whl)
cp "$W" "$S" "$WORK/pf-wheels/"
sha256sum "$WORK"/pf-wheels/*.whl
python3 -m venv --system-site-packages "$V"
printf '%s\n' /usr/lib/omarchy-mlx/venv/lib/python3.14/site-packages > "$V/lib/python3.14/site-packages/omarchy-system-deps.pth"
"$V/bin/python" -m pip install -q --no-deps "$W" "$S" "$LMWHL" 2>&1 | grep -v '^\[notice\]' || true
(cd "$B/head" && bash scripts/apply-mlx-lm-patches.sh "$V") > "$B/pf-apply.log" 2>&1
tail -2 "$B/pf-apply.log"
if grep -q "does not apply" "$B/pf-apply.log"; then
  echo "refuse: patch series did not apply"
  exit 1
fi
echo "$PF_SHA" > "$B/pf-build.done"
du -sh "$B"
df -B1M / | tail -1
echo "== build done"
