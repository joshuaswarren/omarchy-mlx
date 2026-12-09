#!/usr/bin/env bash
# wFK: build wFK/convres-recompute 22464dc (the conv-norm NormApply fold recomputes its row; parent ffc7a50) on the
# 16-inch M1 Max, in the cra/head checkout after the ffc7a50 row has run:
#   cra/head  omarchy_sdpa_split_tests and the release wheel at 22464dc;
#   cra/venv-b  system site packages plus omarchy-system-deps.pth, that wheel, mlx-lm 0.32.0 patched by the series.
# cra/venv keeps the ffc7a50 wheel. The wheel stages the system install's whole-encoder bundle. ccache stays off.
# A class=build row: no GPU work.
set -euo pipefail
HEAD_SHA=22464dc3e142fd46de63f27c19dca7c94b80dcd2
SHORT=${HEAD_SHA:0:7}
REPO=https://github.com/joshuaswarren/omarchy-mlx.git
B=$HOME/scratch/wfk-p2/cra
D=$B/head
VB=$B/venv-b
SITE=$VB/lib/python3.14/site-packages
LMWHL=$HOME/scratch/wfk-p2/wheels/mlx_lm-0.32.0-py3-none-any.whl
export CCACHE_DISABLE=1
export MLX_OMARCHY_WHOLE_BUNDLE_DIR=/usr/lib/omarchy-mlx/venv/lib/python3.14/site-packages/mlx/share/mlx-omarchy/parakeet-1/bundles/parakeet-encoder-whole
[ -f "$B/test-a.done" ] || { echo "refuse: the ffc7a50 test row has not run"; exit 1; }
avail=$(df -B1G --output=avail / | tail -1 | tr -d ' ')
echo "disk avail ${avail} GiB"
[ "$avail" -ge 8 ] || { echo "refuse: ${avail} GiB free, need 8"; exit 1; }
rm -f "$B/build-b.done"
git -C "$D" fetch -q --depth 1 "$REPO" "$HEAD_SHA"
git -C "$D" checkout -q --detach FETCH_HEAD
test "$(git -C "$D" rev-parse HEAD)" = "$HEAD_SHA"
echo "source $D $(git -C "$D" log -1 --format='%H %s')"
(cd "$D" && bash scripts/prepare-mlx.sh) > "$B/b-prepare.log" 2>&1
ninja -C "$D/.work/build-doctest" omarchy_sdpa_split_tests > "$B/b-ninja.log" 2>&1
echo "doctest binary built: omarchy_sdpa_split_tests"
(cd "$D" && bash scripts/build-wheel.sh) > "$B/b-wheel.log" 2>&1
W=$(ls "$D"/dist/mlx_omarchy-*+"$SHORT"-cp314-cp314-linux_aarch64.whl)
S=$(ls "$D"/dist/mlx-*+"$SHORT"-py3-none-any.whl)
[ -d "$VB" ] || python3 -m venv --system-site-packages "$VB"
printf '%s\n' /usr/lib/omarchy-mlx/venv/lib/python3.14/site-packages > "$SITE/omarchy-system-deps.pth"
"$VB/bin/python" -m pip install -q --no-deps --force-reinstall "$W" "$S" "$LMWHL"
(cd "$D" && bash scripts/apply-mlx-lm-patches.sh "$VB") > "$B/b-apply.log" 2>&1
tail -2 "$B/b-apply.log"
export VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/asahi_icd.aarch64.json
out=$("$VB/bin/python" "$HOME/scratch/wfk-p2/mlx_provenance.py" --expect-wheel "$W")
printf '%s\n' "$out" | grep -E '"(verified|dist_version|mx_version|mismatch)"'
printf '%s\n' "$out" | grep -q '"verified": "match"'
printf '%s\n' "$out" | grep -q "+$SHORT"
sha256sum "$W" "$S"
du -sh "$B"
df -B1M / | tail -1
echo "$HEAD_SHA" > "$B/build-b.done"
echo "== build done"
