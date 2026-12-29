#!/usr/bin/env bash
# Stock mlx-lm 0.32 ABBA guard: 4K/1 and 4K/4 against a local model.
# Same wheel, identical installed mlx_lm on both sides; arm A runs with
# MLX_OMARCHY_SERVER_ROLLING_BATCH=0 MLX_OMARCHY_SERVER_ASYNC_DETOKENIZE=0,
# arm B with both =1, each in its own process.
# Usage: run_mlxlm032_abba.sh PYTHON MODEL OUTDIR [-- extra harness opts]
#   e.g. run_mlxlm032_abba.sh /usr/lib/omarchy-mlx/venv/bin/python \
#          /path/to/model-snapshot /var/tmp/mlxabba -- --logprobs
set -euo pipefail
cd "$(dirname "$0")/.."
python=$1
model=$2
output=$3
shift 3
"$python" -c 'from mlx_lm import __version__ as v; assert v.startswith("0.32"), v'
"$python" scripts/mlxlm032_abba.py "$python" "$model" "$output" "$@"
