#!/usr/bin/env bash
# The standing M1 battery binaries of one omarchy-mlx commit, built on this host in WORK/bbtree (Release, tests on,
# the configure that scripts/ropenormbatch_devbox_doctest.sh uses). CMAKE_BUILD_PARALLEL_LEVEL defaults to 4 to bound
# compiler memory. A class=build row: no GPU work.
set -euo pipefail
: "${WORK:?set WORK to the work directory}"
SHA=${1:?usage: bb-build.sh SHA}
REPO=https://github.com/joshuaswarren/omarchy-mlx.git
tree=$WORK/bbtree
export CCACHE_DISABLE=1
export CMAKE_BUILD_PARALLEL_LEVEL=${CMAKE_BUILD_PARALLEL_LEVEL:-4}
TARGETS="omarchy_runtime_tests omarchy_primitive_tests omarchy_matmul_family_tests omarchy_fast_ops_tests
omarchy_kv_ops_tests omarchy_indexing_ops_tests omarchy_reduce_ops_tests omarchy_shape_ops_tests
omarchy_linalg_ops_tests omarchy_copy_offset_tests omarchy_distributed_tests omarchy_compiled_tape_tests
omarchy_fft_ops_tests omarchy_fft_general_tests omarchy_eig_ops_tests omarchy_take_fill_tests omarchy_conv_tests
omarchy_complex_ops_tests omarchy_select_layout_tests omarchy_fast_regression_tests
omarchy_scatter_determinism_tests omarchy_eq_math_tests omarchy_fused_chain_tests omarchy_error_contract_tests
omarchy_ane_bundle_tests omarchy_capability_sim_tests"
avail=$(df -B1G --output=avail / | tail -1 | tr -d ' ')
echo "host $(hostname) kernel $(uname -r) disk avail ${avail} GiB jobs $CMAKE_BUILD_PARALLEL_LEVEL"
[ "$avail" -ge 12 ] || { echo "refuse: ${avail} GiB free, need 12"; exit 1; }
pacman -Q gcc cmake shaderc glslang ninja python
[ -d "$tree/.git" ] || git init -q "$tree"
echo running > "$WORK/bb-build.done"
git -C "$tree" fetch -q --depth 1 "$REPO" "$SHA"
git -C "$tree" checkout -q --detach FETCH_HEAD
test "$(git -C "$tree" rev-parse HEAD)" = "$SHA"
echo "source head $(git -C "$tree" log -1 --format='%H %s') at $(date -u +%T)"
(cd "$tree" && bash scripts/prepare-mlx.sh) > "$WORK/bb-prepare.log" 2>&1
# Arch's openblas ships cblas.h and lapacke.h only in /usr/include/openblas, where MLX's CPU backend does not look
# (scripts/build-wheel.sh passes the same two directories).
blas=()
[ -f /usr/include/cblas.h ] || blas+=(-DBLAS_INCLUDE_DIRS=/usr/include/openblas)
[ -f /usr/include/lapacke.h ] || blas+=(-DLAPACK_INCLUDE_DIRS=/usr/include/openblas)
if ! cmake -S "$tree/.work/mlx" -B "$tree/.work/build-doctest" -G Ninja \
  -DMLX_BUILD_OMARCHY=ON -DMLX_BUILD_CPU=ON -DMLX_BUILD_METAL=OFF -DMLX_BUILD_CUDA=OFF \
  -DMLX_BUILD_TESTS=ON -DMLX_BUILD_EXAMPLES=OFF -DMLX_BUILD_BENCHMARKS=OFF -DCMAKE_BUILD_TYPE=Release "${blas[@]}" \
  > "$WORK/bb-cmake.log" 2>&1; then
  tail -12 "$WORK/bb-cmake.log"
  echo "refuse: battery configure failed"
  exit 1
fi
# shellcheck disable=SC2086 # TARGETS is a word list
if ! cmake --build "$tree/.work/build-doctest" --target $TARGETS > "$WORK/bb-ninja.log" 2>&1; then
  tail -30 "$WORK/bb-ninja.log"
  echo "refuse: battery build failed"
  exit 1
fi
echo "built at $(date -u +%T)"
for t in $TARGETS; do
  find "$tree/.work/build-doctest" -name "$t" -type f -perm -u+x | head -1
done > "$WORK/bb-binaries.txt"
wc -l < "$WORK/bb-binaries.txt"
echo "$SHA" > "$WORK/bb-build.done"
echo "== build done"
