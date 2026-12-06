#!/bin/bash
# #9506: SDPA outgate epilogue A/B on Arc Pro B60, Inkling-2-Mini decode.
set -u
VENV=/home/joshuawarren/.venvs/w9D-matrix
MODEL=/home/joshuawarren/scratch/w85-xbf16/inkling-mini-trimmed
cd /home/joshuawarren/scratch/w9D-matrix
"$VENV/bin/python" mlx_provenance.py | grep -q '"verified": "match"' || {
  echo "PROVENANCE REFUSAL" >&2; exit 1; }
for OG in 0 1; do
  echo "=== SDPA_OUTGATE=$OG ==="
  for rep in 1 2; do
    echo "--- rep $rep ---"
    env MLX_OMARCHY_SDPA_OUTGATE=$OG "$VENV/bin/python" bench.py "$MODEL" 64 512 2>&1 | tail -5
  done
done
echo "=== DONE ==="
