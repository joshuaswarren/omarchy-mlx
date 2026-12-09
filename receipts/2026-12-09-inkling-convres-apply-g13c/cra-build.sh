#!/usr/bin/env bash
# wFK: build wFK/convres-apply-g13c ffc7a50 (the Inkling conv-norm split + NormApply as two dispatches on G13C;
# parent main 4f413ce) on the 16-inch M1 Max under ~/scratch/wfk-p2/cra, on disk.
#   head/  omarchy_sdpa_split_tests, the release wheel, and a venv (system site packages plus
#          omarchy-system-deps.pth for mlx-lm's dependencies) with that wheel and mlx-lm 0.32.0 patched by the
#          branch's series;
#   base/  omarchy_sdpa_split_tests at main 4f413ce, to classify head failures against main.
# The wheel stages the system install's whole-encoder bundle. ccache stays off. A class=build row: no GPU work.
set -euo pipefail
HEAD_SHA=ffc7a501bdea665fdaa69bd02d467311ad1ea7cb
BASE_SHA=4f413ce5597078a71e1fdda7b4c9ceb6e03d2cea
SHORT=${HEAD_SHA:0:7}
REPO=https://github.com/joshuaswarren/omarchy-mlx.git
B=$HOME/scratch/wfk-p2/cra
SITE=$B/venv/lib/python3.14/site-packages
LMWHL=$HOME/scratch/wfk-p2/wheels/mlx_lm-0.32.0-py3-none-any.whl
export CCACHE_DISABLE=1
export MLX_OMARCHY_WHOLE_BUNDLE_DIR=/usr/lib/omarchy-mlx/venv/lib/python3.14/site-packages/mlx/share/mlx-omarchy/parakeet-1/bundles/parakeet-encoder-whole
avail=$(df -B1G --output=avail / | tail -1 | tr -d ' ')
echo "disk avail ${avail} GiB"
[ "$avail" -ge 20 ] || { echo "refuse: ${avail} GiB free, need 20"; exit 1; }
mkdir -p "$B"
rm -f "$B/build.done"

# checkout DIR SHA: a shallow fetch of exactly SHA, checked out detached
checkout() {
  [ -d "$1/.git" ] || git init -q "$1"
  git -C "$1" fetch -q --depth 1 "$REPO" "$2"
  git -C "$1" checkout -q --detach FETCH_HEAD
  test "$(git -C "$1" rev-parse HEAD)" = "$2"
  echo "source $1 $(git -C "$1" log -1 --format='%H %s')"
}

# doctests NAME TARGET...: prepare NAME's MLX tree and build the named doctest binaries
doctests() {
  local name=$1 dir=$B/$1
  shift
  (cd "$dir" && bash scripts/prepare-mlx.sh) > "$B/$name-prepare.log" 2>&1
  cmake -S "$dir/.work/mlx" -B "$dir/.work/build-doctest" -G Ninja -DCMAKE_BUILD_TYPE=Release \
    -DMLX_BUILD_OMARCHY=ON -DMLX_BUILD_TESTS=ON -DMLX_BUILD_PYTHON_BINDINGS=OFF \
    -DMLX_BUILD_BENCHMARKS=OFF -DMLX_BUILD_EXAMPLES=OFF -DBUILD_SHARED_LIBS=OFF \
    -DMLX_USE_CCACHE=OFF -DBLAS_INCLUDE_DIRS=/usr/include/openblas \
    -DLAPACK_INCLUDE_DIRS=/usr/include/openblas > "$B/$name-cmake.log" 2>&1
  ninja -C "$dir/.work/build-doctest" "$@" > "$B/$name-ninja.log" 2>&1
  echo "$name doctest binaries built: $*"
}

checkout "$B/head" "$HEAD_SHA"
checkout "$B/base" "$BASE_SHA"
doctests head omarchy_sdpa_split_tests
doctests base omarchy_sdpa_split_tests
(cd "$B/head" && bash scripts/build-wheel.sh) > "$B/wheel.log" 2>&1
W=$(ls "$B"/head/dist/mlx_omarchy-*+"$SHORT"-cp314-cp314-linux_aarch64.whl)
S=$(ls "$B"/head/dist/mlx-*+"$SHORT"-py3-none-any.whl)
[ -d "$B/venv" ] || python3 -m venv --system-site-packages "$B/venv"
printf '%s\n' /usr/lib/omarchy-mlx/venv/lib/python3.14/site-packages > "$SITE/omarchy-system-deps.pth"
"$B/venv/bin/python" -m pip install -q --no-deps --force-reinstall "$W" "$S" "$LMWHL"
(cd "$B/head" && bash scripts/apply-mlx-lm-patches.sh "$B/venv") > "$B/apply.log" 2>&1
tail -2 "$B/apply.log"
export VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/asahi_icd.aarch64.json
out=$("$B/venv/bin/python" "$HOME/scratch/wfk-p2/mlx_provenance.py" --expect-wheel "$W")
printf '%s\n' "$out" | grep -E '"(verified|dist_version|mx_version|mismatch)"'
printf '%s\n' "$out" | grep -q '"verified": "match"'
printf '%s\n' "$out" | grep -q "+$SHORT"
sha256sum "$W" "$S"
du -sh "$B"
df -B1M / | tail -1
echo "$HEAD_SHA" > "$B/build.done"
echo "== build done"
