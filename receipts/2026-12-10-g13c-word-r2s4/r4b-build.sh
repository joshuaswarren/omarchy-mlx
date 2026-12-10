#!/usr/bin/env bash
# Release wheel for the G13C Word R2S4 / shared lm_head picks rerun on the 16-inch M1 Max: the change on main
# 07508f38 (1337b7d0, the same patch as PR head 5ad882a2 on 3795c0a1) built in cra/base after cb-build.sh, copied to
# r4b-wheels with a venv (cra/venv-r4b) carrying mlx-lm 0.32.0 patched by its own tree's series. The main side is
# cra/venv-cbm from cb-build.sh. ccache stays off. A class=build row: no GPU work.
set -euo pipefail
: "${WORK:?set WORK to the work directory}"
HEAD_SHA=${1:?usage: r4b-build.sh HEAD_SHA}
REPO=https://github.com/joshuaswarren/omarchy-mlx.git
B=$WORK/cra
LMWHL=$WORK/wheels/mlx_lm-0.32.0-py3-none-any.whl
export CCACHE_DISABLE=1
export MLX_OMARCHY_WHOLE_BUNDLE_DIR=/usr/lib/omarchy-mlx/venv/lib/python3.14/site-packages/mlx/share/mlx-omarchy/parakeet-1/bundles/parakeet-encoder-whole
avail=$(df -B1G --output=avail / | tail -1 | tr -d ' ')
echo "disk avail ${avail} GiB"
[ "$avail" -ge 6 ] || { echo "refuse: ${avail} GiB free, need 6"; exit 1; }
rm -f "$B/r4b-build.done"
mkdir -p "$WORK/r4b-wheels"
tree=$B/base
venv=$B/venv-r4b
[ ! -e "$venv" ] || { echo "refuse: $venv exists"; exit 1; }
git -C "$tree" fetch -q --depth 1 "$REPO" "$HEAD_SHA"
git -C "$tree" checkout -q --detach FETCH_HEAD
test "$(git -C "$tree" rev-parse HEAD)" = "$HEAD_SHA"
echo "source base $(git -C "$tree" log -1 --format='%H %s')"
(cd "$tree" && bash scripts/prepare-mlx.sh) > "$B/r4b-prepare.log" 2>&1
(cd "$tree" && bash scripts/build-wheel.sh) > "$B/r4b-wheel.log" 2>&1
w=$(ls "$tree"/dist/mlx_omarchy-*+"${HEAD_SHA:0:7}"-cp314-cp314-linux_aarch64.whl)
s=$(ls "$tree"/dist/mlx-*+"${HEAD_SHA:0:7}"-py3-none-any.whl)
cp "$w" "$s" "$WORK/r4b-wheels/"
python3 -m venv --system-site-packages "$venv"
printf '%s\n' /usr/lib/omarchy-mlx/venv/lib/python3.14/site-packages \
  > "$venv/lib/python3.14/site-packages/omarchy-system-deps.pth"
"$venv/bin/python" -m pip install -q --no-deps "$w" "$s" "$LMWHL" 2>&1 | grep -v '^\[notice\]' || true
(cd "$tree" && bash scripts/apply-mlx-lm-patches.sh "$venv") > "$B/r4b-apply.log" 2>&1
tail -2 "$B/r4b-apply.log"
if grep -q "does not apply" "$B/r4b-apply.log"; then
  echo "refuse: patch series did not apply"
  exit 1
fi
sha256sum "$WORK"/r4b-wheels/*.whl
echo "$HEAD_SHA" > "$B/r4b-build.done"
df -B1M / | tail -1
echo "== build done"
