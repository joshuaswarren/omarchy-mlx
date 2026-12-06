#!/bin/bash
# DEFER_COMMIT A/B on Arc Pro B60, Inkling-2-Mini decode.
set -u
PY=/home/joshuawarren/.venvs/w9D-matrix/bin/python
B=/home/joshuawarren/scratch/w9D-matrix
INK=/home/joshuawarren/.cache/huggingface/hub/models--mlx-community--Inkling-2-Mini-4bit/snapshots/9c0e2960609ba7cb40daf92c6f7bf8ed56e1dd62
cd "$B"
"$PY" mlx_provenance.py | grep -q '"verified": "match"' || {
  echo "PROVENANCE REFUSAL" >&2; exit 1; }
echo "=== DEFER_COMMIT=0 (baseline) ==="
MLX_OMARCHY_DEFER_COMMIT=0 $PY -u $B/bench.py $INK 64 512
echo "=== DEFER_COMMIT=1 ==="
MLX_OMARCHY_DEFER_COMMIT=1 $PY -u $B/bench.py $INK 64 512
echo "=== DEFER_COMMIT=1 + BATCH_WORK=4096 ==="
MLX_OMARCHY_DEFER_COMMIT=1 MLX_OMARCHY_BATCH_WORK=4096 $PY -u $B/bench.py $INK 64 512
