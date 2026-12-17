#!/bin/bash
# BEY-05 r3: current-main wheel env-matrix + regression cells on jw16 G13C.
set -uo pipefail
R3=$HOME/scratch/wAY-bey05-r3
WT=$R3/wt
VENV=$HOME/venvs/wAY-bey05-r3
PY=$VENV/bin/python
export MLX_OMARCHY_NO_MLXLM_WARNING=1
WHEEL=$(ls -t $WT/dist/mlx_omarchy-*.whl 2>/dev/null | head -1)
if [ -z "$WHEEL" ]; then echo "NO-WHEEL"; exit 9; fi
ALIAS=$(ls -t $WT/dist/mlx-*.whl 2>/dev/null | head -1)
echo "wheel: $WHEEL"
echo "alias: $ALIAS"
$PY -m pip install --no-deps --force-reinstall --quiet $ALIAS $WHEEL || { echo "PIP-FAIL"; exit 8; }
$PY - <<PYEOF
import mlx_omarchy, mlx.core as mx
print("omarchy:", getattr(mlx_omarchy, "__version__", "?"))
try:
    print("device:", mx.metal.device_info())
except Exception as e:
    print("device-info-err", e)
PYEOF
OUT=$R3/results-r3.jsonl
: > $OUT
run() { echo "=== $* ==="; $PY $R3/run-abba.py --venv $VENV --wt $WT --wheel $WHEEL --out $OUT "$@" || echo "CELL-FAIL rc=$?"; }
run --cell 4b2048 --arms ship,blk6,blk8,lm16 --pairs 4
run --cell 4b512 --arms ship,lm16 --pairs 3
run --cell 9b2048 --arms ship,lm16 --pairs 3
echo "ALL-DONE"
