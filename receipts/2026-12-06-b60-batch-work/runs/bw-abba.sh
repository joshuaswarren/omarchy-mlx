#!/bin/bash
# #9509: BATCH_WORK parity ABBA on B60 — idsha must be identical across arms.
set -u
PY=/home/joshuawarren/.venvs/w9D-matrix/bin/python
INK=/home/joshuawarren/.cache/huggingface/hub/models--mlx-community--Inkling-2-Mini-4bit/snapshots/9c0e2960609ba7cb40daf92c6f7bf8ed56e1dd62
cd /home/joshuawarren/scratch/w9D-matrix

# Provenance gate: prove the loaded libmlx is the wheel the venv claims.
# Fails closed — a mismatch aborts the run, not just a warning.
"$PY" mlx_provenance.py | tee provenance-gate.txt
"$PY" mlx_provenance.py | grep -q '"verified": "match"' || {
  echo "PROVENANCE REFUSAL: loaded binary does not match installed wheel" >&2
  exit 1
}

for ARM in 5000 120000 120000 5000; do
  echo "=== ABBA BATCH_WORK=$ARM ==="
  env MLX_OMARCHY_BATCH_WORK=$ARM $PY -u bench-sha.py $INK 64 512 2>&1 | grep -v "GPU heap"
done
echo "=== DONE ==="
