#!/usr/bin/env bash
# The one CI command the Darkhorse T3 pool runs, from the extracted source
# root (scripts/ci/darkhorse_build.py copies this next to the extracted tree
# and its prompt binds the exact command). The dispatcher only accepts the
# run when ../passed carries the pinned commit, so a partial run is a fail.
set -euo pipefail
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
