#!/usr/bin/env bash
# Darkhorse plain-command worker. The dispatch is data, never a shell command.
set -euo pipefail
sha=${1:?commit}
run=${2:?run directory}
IFS= read -r request
[[ $request == *": build joshuaswarren/omarchy-mlx $sha tier=T3" ]] || exit 2
# The adapter needs an immediate reply. The caller waits for process exit
# and the matching success marker, not just this acknowledgement.
printf 'accepted %s\n' "$sha"
exec >"$run/build.log" 2>&1
set -x
mkdir "$run/src"
git archive "$sha" | tar -x -C "$run/src"
cd "$run/src"
unset MLX_OMARCHY_WORK_DIR
bash scripts/prepare-mlx.sh
export CMAKE_BUILD_PARALLEL_LEVEL=${CMAKE_BUILD_PARALLEL_LEVEL:-4}
cmake -S .work/mlx -B .work/build -G Ninja \
  -DMLX_BUILD_OMARCHY=ON -DMLX_BUILD_CPU=ON \
  -DMLX_BUILD_METAL=OFF -DMLX_BUILD_CUDA=OFF \
  -DMLX_BUILD_TESTS=ON -DMLX_BUILD_EXAMPLES=OFF \
  -DMLX_BUILD_BENCHMARKS=OFF -DMLX_BUILD_PYTHON_BINDINGS=OFF \
  -DCMAKE_EXPORT_COMPILE_COMMANDS=ON -DCMAKE_BUILD_TYPE=Release
cmake --build .work/build --target omarchy_shaders omarchy_sparse_format_names omarchy_m2v_route_tests
ctest --test-dir .work/build -R '^omarchy_m2v_route_tests$' --no-tests=error --output-on-failure
python3 scripts/ci/quant_dispatch_parity.py check
python3 scripts/ci/omarchy_syntax_check.py .work/build --jobs "$CMAKE_BUILD_PARALLEL_LEVEL" --require-tests
printf '%s\n' "$sha" >"$run/passed"
