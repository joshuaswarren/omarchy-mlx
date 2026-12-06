#!/bin/bash
# #9477: MLX_OMARCHY_BATCH_WORK sweep on Arc Pro B60, Inkling-2-Mini decode.
# Fallback is 5000 WG/submit (~58 submits/tok in census). Sweep prices a
# calibrated kBatchWorkCalibration row. bench.py <snap> <n_gen> <prompt_toks>.
set -u
VENV=/home/joshuawarren/.venvs/w9D-matrix
MODEL=/home/joshuawarren/scratch/w85-xbf16/inkling-mini-trimmed
cd /home/joshuawarren/scratch/w9D-matrix
"$VENV/bin/python" scripts/mlx_provenance.py 2>/dev/null | tail -3 || true
for BW in 5000 60000 120000 0 20000; do
  echo "=== BATCH_WORK=$BW ==="
  for rep in 1 2; do
    echo "--- rep $rep ---"
    env MLX_OMARCHY_BATCH_WORK=$BW "$VENV/bin/python" bench.py "$MODEL" 64 512 2>&1 | tail -5
  done
done
echo "=== DONE ==="
#!/bin/bash
set -u
PY=/home/joshuawarren/.venvs/w9D-matrix/bin/python
B=/home/joshuawarren/scratch/w9D-matrix
INK=/home/joshuawarren/.cache/huggingface/hub/models--mlx-community--Inkling-2-Mini-4bit/snapshots/9c0e2960609ba7cb40daf92c6f7bf8ed56e1dd62
echo "=== DEFER_COMMIT=0 (baseline) ==="
MLX_OMARCHY_DEFER_COMMIT=0 $PY -u $B/bench.py $INK 64 512
echo "=== DEFER_COMMIT=1 ==="
MLX_OMARCHY_DEFER_COMMIT=1 $PY -u $B/bench.py $INK 64 512
echo "=== DEFER_COMMIT=1 + BATCH_WORK=4096 ==="
MLX_OMARCHY_DEFER_COMMIT=1 MLX_OMARCHY_BATCH_WORK=4096 $PY -u $B/bench.py $INK 64 512
#!/bin/bash
# #9506: SDPA outgate epilogue A/B on Arc Pro B60, Inkling-2-Mini decode.
# Fused InklingGatedMul-into-SDPA exists but BMG isn't in
# sdpa_outgate_default's device list; MLX_OMARCHY_SDPA_OUTGATE opts in.
set -u
VENV=/home/joshuawarren/.venvs/w9D-matrix
MODEL=/home/joshuawarren/scratch/w85-xbf16/inkling-mini-trimmed
cd /home/joshuawarren/scratch/w9D-matrix
for OG in 0 1; do
  echo "=== SDPA_OUTGATE=$OG ==="
  for rep in 1 2; do
    echo "--- rep $rep ---"
    env MLX_OMARCHY_SDPA_OUTGATE=$OG "$VENV/bin/python" bench.py "$MODEL" 64 512 2>&1 | tail -5
  done
done
echo "=== DONE ==="
