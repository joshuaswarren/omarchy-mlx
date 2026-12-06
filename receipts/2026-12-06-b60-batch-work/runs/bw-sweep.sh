#!/bin/bash
# #9477: MLX_OMARCHY_BATCH_WORK sweep on Arc Pro B60, Inkling-2-Mini decode.
# Fallback is 5000 WG/submit (~58 submits/tok in census). Sweep prices a
# calibrated kBatchWorkCalibration row. bench.py <snap> <n_gen> <prompt_toks>.
set -u
VENV=/home/joshuawarren/.venvs/w9D-matrix
MODEL=/home/joshuawarren/scratch/w85-xbf16/inkling-mini-trimmed
cd /home/joshuawarren/scratch/w9D-matrix

# Provenance gate: prove the loaded libmlx is the wheel the venv claims.
# Fails closed — a mismatch aborts the run, not just a warning.
"$VENV/bin/python" mlx_provenance.py | tee provenance-gate.txt
"$VENV/bin/python" mlx_provenance.py | grep -q '"verified": "match"' || {
  echo "PROVENANCE REFUSAL: loaded binary does not match installed wheel" >&2
  exit 1
}

for BW in 5000 60000 120000 0 20000; do
  echo "=== BATCH_WORK=$BW ==="
  for rep in 1 2; do
    echo "--- rep $rep ---"
    env MLX_OMARCHY_BATCH_WORK=$BW "$VENV/bin/python" bench.py "$MODEL" 64 512 2>&1 | tail -5
  done
done
echo "=== DONE ==="
