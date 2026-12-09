#!/usr/bin/env bash
# ABBA-interleaved 4-leg decode bench against the exported step graph.
# Runs python/cpp/zig/rust then rust/zig/cpp/python under the GPU lock and
# writes out/abba-{a1..a4,b1..b4}.ndjson. Usage: tools/step-shootout/abba.sh
set -euo pipefail
cd "$(dirname "$0")"

VENV=${MLX_VENV:-$HOME/.local/share/mlx-omarchy/venv}
MLX_LIB=$VENV/lib/python3.14/site-packages/mlx/lib
LOCK=${M1_GPU_LOCK:-/tmp/m1-gpu.lock}
PY=$VENV/bin/python
MODEL=${MODEL:-$HOME/.cache/huggingface/hub/models--SiddhJagani--Qwen3.8-2B-mlx-4Bit/snapshots}

if [[ ${1:-} != --inner ]]; then
    exec flock -w 2400 "$LOCK" bash "$0" --inner
fi

model_snap=$(ls -d "$MODEL"/*/ | head -1)
"$PY" ../../scripts/mlx_provenance.py 2>/dev/null || true

run_leg() {
    local leg=$1 tag=$2
    case $leg in
        python) "$PY" python_step.py run "$model_snap" 32 "out/abba-$tag.ndjson" out/prompt_ids.txt ;;
        cpp)    LD_LIBRARY_PATH="$MLX_LIB" out/step_cpp out/prefill.mlxfn out/step.mlxfn out/prompt_ids.txt 32 "out/abba-$tag.ndjson" ;;
        zig)    out/step_zig out/prefill.mlxfn out/step.mlxfn out/prompt_ids.txt 32 2>"out/abba-$tag.ndjson" ;;
        rust)   out/step_rs out/prefill.mlxfn out/step.mlxfn out/prompt_ids.txt 32 "out/abba-$tag.ndjson" ;;
    esac
}

run_leg python a1
run_leg cpp a2
run_leg zig a3
run_leg rust a4
run_leg rust b4
run_leg zig b3
run_leg cpp b2
run_leg python b1
